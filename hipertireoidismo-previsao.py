# PREVISÃO DE HIPERTIREOIDISMO DATASET
# 1. SOBRE A BASE DE DADOS
# Esse conjunto de dados reúne informações sobre pacientes. O objetivo do projeto é prever o diagnóstico de
# hipertireoidismo com base em uma série de exames laboratoriais e históricos médicos dos pacientes.

# 1. Importando bibliotecas
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 2. Importando base de dados
pd.set_option("display.max_columns", None)
base = pd.read_csv("Base_M43_Pratique_Hypothyroid.csv", sep = ",")
print(base.head())

# ============================
# DESCRIÇÃO DAS VARIÁVEIS
# ============================

# Demográficas:
# age: Idade (anos).
# sex: Sexo registrado (F/M).

# Histórico médico e condições clínicas:
# on thyroxine: Uso de tiroxina (tratamento para hipotireoidismo).
# query on thyroxine: Investigação relacionada ao uso de tiroxina.
# on antithyroid medication: Uso de medicamentos antitireoidianos.
# sick: Paciente doente.
# pregnant: Gravidez.
# thyroid surgery: Histórico de cirurgia na tireoide.
# I131 treatment: Tratamento com iodo radioativo.
# query hypothyroid / query hyperthyroid: Suspeita ou investigação de hipo/hipertireoidismo.
# lithium: Uso de lítio.
# goitre: Presença de bócio.
# tumor: Registro de tumor.
# hypopituitary: Hipopituitarismo (deficiência de hormônios hipofisários).
# psych: Registro de condição psiquiátrica.

# Exames laboratoriais:
# TSH measured / TSH: Indica se o exame foi realizado / valor do TSH.
# T3 measured / T3: Indica se o exame foi realizado / valor de triiodotironina.
# TT4 measured / TT4: Indica se o exame foi realizado / valor de T4 total.
# T4U measured / T4U: Indica se o exame foi realizado / captação de T4.
# FTI measured / FTI: Indica se foi calculado / índice de tiroxina livre.
# TBG measured / TBG: Indica se foi medida / concentração da proteína transportadora de hormônios tireoidianos.

# Outras:
# referral source: Origem do encaminhamento do paciente.
# binaryclass: Variável-alvo (target), utilizada para classificação diagnóstica.

# OBSERVAÇÕES:
# - Variáveis iniciadas por "query" indicam suspeitas ou investigações,
#   não necessariamente diagnósticos confirmados.
# - Avaliar multicolinearidade entre as variáveis laboratoriais,
#   especialmente TSH, T3, TT4, T4U e FTI.
# - Avaliar dados ausentes e a relação entre as variáveis "measured"
#   e seus respectivos resultados laboratoriais.

# O problema de negócio deste projeto consiste em desenvolver uma solução baseada em Machine Learning capaz de identificar
# padrões nos dados clínicos e laboratoriais de pacientes, permitindo classificar indivíduos de acordo com a presença ou
# ausência de hipertireoidismo. A proposta busca explorar o potencial dos dados para apoiar processos de identificação e
# avaliação de pacientes, contribuindo para a tomada de decisão e para a identificação de possíveis casos que necessitem
# de investigação clínica. Para isso, foi desenvolvido um modelo de aprendizado supervisionado do tipo classificação
# binária, utilizando como variável-alvo a coluna binaryClass, cujas categorias serão codificadas como 1 (Positivo) e 0 (Negativo).

# ============================================================
# TRATAMENTO DE DADOS
# ============================================================

# CONHECIMENTO E INSPEÇÃO INICIAL DOS DADOS

print(base.head(10))
print(base.tail(10))
print(base.shape)
print(base.dtypes)  # Todas as variáveis estão classificadas como str
print(base.info())
print(base.describe())

# IDENTIFICAÇÃO E SUBSTITUIÇÃO DE VALORES INVÁLIDOS
# Verificando a ocorrência de valores inválidos em toda a base
print((base == '?').sum())

# Substituindo valores inválidos por NaN
base = base.replace('?', np.nan)

# Criando uma cópia sem imputação para a etapa de modelagem.
# A base original continuará sendo utilizada nas análises exploratórias.
base_modelagem = base.copy()

# Conferindo a substituição
print((base == '?').sum())

# TRATAMENTO DE VALORES AUSENTES
# Identificação da porcentagem de valores ausentes
print("Valores ausentes por variável (%):")
print(base.isnull().mean() * 100)

# As variáveis com valores ausentes são: AGE, SEX, TSH, T3, TT4, T4U, FTI e TBG

# AGE
# Conversão do tipo de dado
base['age'] = pd.to_numeric(base['age'], errors='coerce')

# Identificação e tratamento de valores ausentes
print("Valores ausentes:", base['age'].isnull().sum())
print("Média:", base['age'].mean())
print("Mediana:", base['age'].median())

# Imputação dos valores ausentes pela mediana
base['age'] = base['age'].fillna(base['age'].median())
print("Valores ausentes após imputação:", base['age'].isnull().sum())

# SEX
print(base['sex'].describe())

# Identificação e tratamento de valores ausentes
print("Porcentagem de valores ausentes:")
print(base['sex'].isnull().mean() * 100)

# A coluna possui aproximadamente 3,9% de valores ausentes.
# Os valores serão substituídos pela moda para evitar perda de informação.

print("Moda:")
print(base['sex'].mode()[0])

# Imputação dos valores ausentes pela moda (F)
base['sex'] = base['sex'].fillna('F')

print("Valores ausentes após imputação:")
print(base['sex'].isnull().sum())

# TSH
base['TSH'] = pd.to_numeric(base['TSH'], errors='coerce')
print("Valores ausentes (%):", base['TSH'].isnull().mean() * 100)
print("Média:", base['TSH'].mean())
print("Mediana:", base['TSH'].median())
print(base['TSH'].describe())

# Presença de valores extremos elevados; a mediana é menos sensível
# a esses valores. Os ausentes serão substituídos pela mediana.
base['TSH'] = base['TSH'].fillna(base['TSH'].median())
print("Valores ausentes após imputação:", base['TSH'].isnull().sum())

# T3
base['T3'] = pd.to_numeric(base['T3'], errors='coerce')
print("Valores ausentes (%):", base['T3'].isnull().mean() * 100)
print("Média:", base['T3'].mean())
print("Mediana:", base['T3'].median())
print(base['T3'].describe())

# Média e mediana relativamente próximas; os ausentes serão
# substituídos pela mediana. A distribuição será investigada posteriormente.
base['T3'] = base['T3'].fillna(base['T3'].median())
print("Valores ausentes após imputação:", base['T3'].isnull().sum())

# TT4
base['TT4'] = pd.to_numeric(base['TT4'], errors='coerce')
print("Valores ausentes (%):", base['TT4'].isnull().mean() * 100)
print("Média:", base['TT4'].mean())
print("Mediana:", base['TT4'].median())
print(base['TT4'].describe())

# Imputação dos valores ausentes pela mediana
base['TT4'] = base['TT4'].fillna(base['TT4'].median())
print("Valores ausentes após imputação:", base['TT4'].isnull().sum())

# T4U
base['T4U'] = pd.to_numeric(base['T4U'], errors='coerce')
print("Valores ausentes (%):", base['T4U'].isnull().mean() * 100)
print("Média:", base['T4U'].mean())
print("Mediana:", base['T4U'].median())
print(base['T4U'].describe())

# Imputação dos valores ausentes pela mediana
base['T4U'] = base['T4U'].fillna(base['T4U'].median())
print("Valores ausentes após imputação:", base['T4U'].isnull().sum())

# FTI
base['FTI'] = pd.to_numeric(base['FTI'], errors='coerce')
print("Valores ausentes (%):", base['FTI'].isnull().mean() * 100)
print("Média:", base['FTI'].mean())
print("Mediana:", base['FTI'].median())
print(base['FTI'].describe())

# Imputação dos valores ausentes pela mediana
base['FTI'] = base['FTI'].fillna(base['FTI'].median())
print("Valores ausentes após imputação:", base['FTI'].isnull().sum())

# TBG
base['TBG'] = pd.to_numeric(base['TBG'], errors='coerce')
print("Valores ausentes (%):", base['TBG'].isnull().mean() * 100)

# Variável com 100% de valores ausentes; será removida.
base = base.drop(columns=['TBG'])

# TBG MEASURED
print(base['TBG measured'].describe())
print(base['TBG measured'].value_counts(normalize=True) * 100)

# Variável sem variabilidade (apenas uma categoria); será removida.
base = base.drop(columns=['TBG measured'])

print(base.isnull().mean() * 100)

# TRATAMENTO DA VARIÁVEL AGE
# Análise estatística descritiva
print(base['age'].describe())

# Identificação de valores extremos
# 10 menores idades
print("Menores idades:")
print(base['age'].nsmallest(10))

# Existem valores baixos recorrentes, como 1 e 2 anos, que podem representar pacientes de pouca idade.

# 10 maiores idades
print("Maiores idades:")
print(base['age'].nlargest(10))

# Identificado um valor extremo de 455 anos, provavelmente decorrente de erro de digitação.

# Identificação de outliers pelo método IQR
coluna = 'age'
Q1 = base[coluna].quantile(0.25)
Q3 = base[coluna].quantile(0.75)
IQR = Q3 - Q1
limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Limite inferior:", limite_inferior)
print("Limite superior:", limite_superior)

# Identificação dos outliers
outliers = base[
    (base[coluna] < limite_inferior) |
    (base[coluna] > limite_superior)
]

print("Número de outliers:", len(outliers))
print(outliers)

# O método IQR identificou apenas um único valor extremo, esse valor é, provavelmente, um erro de digitação,
# ele será substituído pelo valor da mediana para evitar perda de informação.

# Tratamento do valor extremo
# Substituindo a idade de 455 anos pela mediana
mediana = base['age'].median()
base.loc[base['age'] > 200, 'age'] = mediana

# Análise da distribuição
# Boxplot
plt.figure(figsize=(8, 5))
plt.boxplot(base['age'])
plt.title('Boxplot - Age')
plt.ylabel('Idade')
plt.show()

# Histograma
plt.figure(figsize=(8, 5))
plt.hist(base['age'], bins=20, edgecolor='black')
plt.xlabel('Idade')
plt.ylabel('Frequência')
plt.title('Distribuição das idades dos pacientes')
plt.show()

# Maior concentração de pacientes na faixa dos 60 anos.

# TRATAMENTO DA VARIÁVEL SEX
# Identificação de categorias existentes
print("Categorias encontradas:")
print(base['sex'].unique())

# Verificando se existem categorias diferentes de F e M
print("Categorias inválidas:")
print(base.loc[~base['sex'].isin(['F', 'M']), 'sex'].value_counts())

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['sex'].value_counts())

print("Frequência relativa (%):")
print(base['sex'].value_counts(normalize=True) * 100)

# Aproximadamente 70% dos registros correspondem
# a pacientes do sexo feminino.

# Correção do tipo de dado
print("Tipo original:", base['sex'].dtype)
base['sex'] = base['sex'].astype('category')
print("Tipo após conversão:", base['sex'].dtype)

# TRATAMENTO DA VARIÁVEL ON THYROXINE
print(base['on thyroxine'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['on thyroxine'].unique()) # a variável possui apenas duas categorias (f/t)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['on thyroxine'].value_counts())

print("Frequência relativa (%):")
print(base['on thyroxine'].value_counts(normalize=True) * 100) # A maior parte dos pacientes (~ 87%) não estão em tratamento
# com thyroxine

# Correção do tipo de dado
print("Tipo original:", base['on thyroxine'].dtype)
base['on thyroxine'] = base['on thyroxine'].astype('category')
print("Tipo após conversão:", base['on thyroxine'].dtype)

# TRATAMENTO DA VARIÁVEL QUERY ON THYROXINE
print(base['query on thyroxine'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['query on thyroxine'].unique()) # a variável possui apenas duas categorias (f/t)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['query on thyroxine'].value_counts())

print("Frequência relativa (%):")
print(base['query on thyroxine'].value_counts(normalize=True) * 100) # não houve investigação sobre o uso de thyroxine
# para a maioria dos pacientes (~ 99%)

# Correção do tipo de dado
print("Tipo original:", base['query on thyroxine'].dtype)
base['query on thyroxine'] = base['query on thyroxine'].astype('category')
print("Tipo após conversão:", base['query on thyroxine'].dtype)

# TRATAMENTO DA VARIÁVEL ON ANTITHYROID MEDICATION
print(base['on antithyroid medication'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['on antithyroid medication'].unique()) # a variável possui apenas duas categorias (f/t)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['on antithyroid medication'].value_counts())

print("Frequência relativa (%):")
print(base['on antithyroid medication'].value_counts(normalize=True) * 100) # a maior parte dos pacientes não fazem
# uso de antithyroid (~ 98%)

# Correção do tipo de dado
print("Tipo original:", base['on antithyroid medication'].dtype)
base['on antithyroid medication'] = base['on antithyroid medication'].astype('category')
print("Tipo após conversão:", base['on antithyroid medication'].dtype)

# TRATAMENTO DA VARIÁVEL SICK
print(base['sick'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['sick'].unique()) # a variável também possui apenas duas categorias (t/f)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['sick'].value_counts())

print("Frequência relativa (%):")
print(base['sick'].value_counts(normalize=True) * 100) # a maioria dos pacientes não está doente (~ 96%)

# Correção do tipo de dado
print("Tipo original:", base['sick'].dtype)
base['sick'] = base['sick'].astype('category')
print("Tipo após conversão:", base['sick'].dtype)

# TRATAMENTO DA VARIÁVEL PREGNANT
print(base['pregnant'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['pregnant'].unique()) # apenas duas categorias

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['pregnant'].value_counts())

print("Frequência relativa (%):")
print(base['pregnant'].value_counts(normalize=True) * 100) # a maioria das pacientes não está grávida (~ 98%)

# Correção do tipo de dado
print("Tipo original:", base['pregnant'].dtype)
base['pregnant'] = base['pregnant'].astype('category')
print("Tipo após conversão:", base['pregnant'].dtype)

# TRATAMENTO DA VARIÁVEL THYROID SURGERY
print(base['thyroid surgery'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['thyroid surgery'].unique())

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['thyroid surgery'].value_counts())

print("Frequência relativa (%):")
print(base['thyroid surgery'].value_counts(normalize=True) * 100) # a maioria dos pacientes não passou por cirurgia na tireoide (~ 98%)

# Correção do tipo de dado
print("Tipo original:", base['thyroid surgery'].dtype)
base['thyroid surgery'] = base['thyroid surgery'].astype('category')
print("Tipo após conversão:", base['thyroid surgery'].dtype)

# TRATAMENTO DA VARIÁVEL I131 TREATMENT
print(base['I131 treatment'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['I131 treatment'].unique())

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['I131 treatment'].value_counts())

print("Frequência relativa (%):")
print(base['I131 treatment'].value_counts(normalize=True) * 100) #

# Correção do tipo de dado
print("Tipo original:", base['I131 treatment'].dtype)
base['I131 treatment'] = base['I131 treatment'].astype('category')
print("Tipo após conversão:", base['I131 treatment'].dtype)

# TRATAMENTO DA VARIÁVEL QUERY HYPOTHYROID
print(base['query hypothyroid'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['query hypothyroid'].unique()) # apenas duas categorias (t/f)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['query hypothyroid'].value_counts())

print("Frequência relativa (%):")
print(base['query hypothyroid'].value_counts(normalize=True) * 100) # cerca de 94% dos pacientes não têm suspeita de hipotireoidismo

# Correção do tipo de dado
print("Tipo original:", base['query hypothyroid'].dtype)
base['query hypothyroid'] = base['query hypothyroid'].astype('category')
print("Tipo após conversão:", base['query hypothyroid'].dtype)

# TRATAMENTO VARIÁVEL QUERY HYPERTHYROID
print(base['query hyperthyroid'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['query hyperthyroid'].unique()) # apenas duas categorias (t/f)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['query hyperthyroid'].value_counts())

print("Frequência relativa (%):")
print(base['query hyperthyroid'].value_counts(normalize=True) * 100) # cerca de 94% dos pacientes não têm suspeita de hipertireoidismo

# Correção do tipo de dado
print("Tipo original:", base['query hyperthyroid'].dtype)
base['query hyperthyroid'] = base['query hyperthyroid'].astype('category')
print("Tipo após conversão:", base['query hyperthyroid'].dtype)

# TRATAMENTO DA VARIÁVEL LITHIUM
print(base['lithium'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['lithium'].unique()) # apenas duas categorias (t/f)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['lithium'].value_counts())

print("Frequência relativa (%):")
print(base['lithium'].value_counts(normalize=True) * 100) # A maior parte dos pacientes, mais de 99%, não fazem uso de lítio

# Correção do tipo de dado
print("Tipo original:", base['lithium'].dtype)
base['lithium'] = base['lithium'].astype('category')
print("Tipo após conversão:", base['lithium'].dtype)

# TRATAMENTO DA VARIÁVEL GOITRE
print(base['goitre'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['goitre'].unique()) # apenas duas categorias (t/f)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['goitre'].value_counts())

print("Frequência relativa (%):")
print(base['goitre'].value_counts(normalize=True) * 100) # A maior parte dos pacientes, mais de 99%, não fazem possui bócio

# Correção do tipo de dado
print("Tipo original:", base['goitre'].dtype)
base['goitre'] = base['goitre'].astype('category')
print("Tipo após conversão:", base['goitre'].dtype)

# TRATAMENTO DA VARIÁVEL TUMOR
print(base['tumor'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['tumor'].unique()) # apenas duas categorias (t/f)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['tumor'].value_counts())

print("Frequência relativa (%):")
print(base['tumor'].value_counts(normalize=True) * 100) # A maior parte dos pacientes, mais de 97%, não têm histórico de tumor

# Correção do tipo de dado
print("Tipo original:", base['tumor'].dtype)
base['tumor'] = base['tumor'].astype('category')
print("Tipo após conversão:", base['tumor'].dtype)

# TRATAMENTO DA VARIÁVEL HYPOPITUITARY
print(base['hypopituitary'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['hypopituitary'].unique()) # apenas duas categorias (t/f)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['hypopituitary'].value_counts())

print("Frequência relativa (%):")
print(base['hypopituitary'].value_counts(normalize=True) * 100)  # A maioria dos pacientes, mais de 99%, não possui deficiência
# de hormônios hipofisários

# Correção do tipo de dado
print("Tipo original:", base['hypopituitary'].dtype)
base['hypopituitary'] = base['hypopituitary'].astype('category')
print("Tipo após conversão:", base['hypopituitary'].dtype)

# TRATAMENTO DA VARIÁVEL PSYCH
print(base['psych'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['psych'].unique()) # apenas duas categorias (t/f)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['psych'].value_counts())

print("Frequência relativa (%):")
print(base['psych'].value_counts(normalize=True) * 100)  # A maioria dos pacientes, mais de 95%, não possui condição psiquiátrica

# Correção do tipo de dado
print("Tipo original:", base['psych'].dtype)
base['psych'] = base['psych'].astype('category')
print("Tipo após conversão:", base['psych'].dtype)

# TRATAMENTO DA VARIÁVEL TSH MEASURED
print(base['TSH measured'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['TSH measured'].unique()) # apenas duas categorias (t/f)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['TSH measured'].value_counts())

print("Frequência relativa (%):")
print(base['TSH measured'].value_counts(normalize=True) * 100)  # A maioria dos pacientes, mais de 90%, tiveram o TSH medido

# Correção do tipo de dado
print("Tipo original:", base['TSH measured'].dtype)
base['TSH measured'] = base['TSH measured'].astype('category')
print("Tipo após conversão:", base['TSH measured'].dtype)

# TRATAMENTO DA VARIÁVEL TSH
print(base['TSH'].describe())

# Identificação de valores extremos
# 10 menores valores de TSH
print("Menores valores:")
print(base['TSH'].nsmallest(10))

# 10 maiores valores de TSH
print("Maiores valores:")
print(base['TSH'].nlargest(10))

# Identificação de outliers pelo método IQR
coluna = 'TSH'
Q1 = base[coluna].quantile(0.25)
Q3 = base[coluna].quantile(0.75)
IQR = Q3 - Q1
limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Limite inferior:", limite_inferior)
print("Limite superior:", limite_superior)

# Identificação dos outliers
outliers = base[
    (base[coluna] < limite_inferior) |
    (base[coluna] > limite_superior)
]

print("Número de outliers:", len(outliers))
print(outliers)

# O método IQR identificou 434 outliers
# Os menores valores são de 0,005, são valores muito baixos, mas plausíveis, porque o TSH pode ficar reduzido em pacientes com hipertireoidismo
# E os maiores valores, de cerca de 530, também são plausíveis porque podem ocorrer em pacientes com alterações na função tireoidiana
# Assim, os valores não serão removidos

# # Análise da distribuição
# # Boxplot
plt.figure(figsize=(8, 5))
plt.boxplot(base['TSH'])
plt.title('Boxplot - TSH')
plt.ylabel('Valor de TSH')
plt.show()
#
# # Histograma
plt.figure(figsize=(8, 5))
plt.hist(base['TSH'], bins=20, edgecolor='black')
plt.xlabel('TSH')
plt.ylabel('Frequência')
plt.title('Distribuição dos valores de TSH dos pacientes')
plt.show() # o histograma mostra uma maior concentração de valores mais baixos

# TRATAMENTO DA VARIÁVEL T3 MEASURED
print(base['T3 measured'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['T3 measured'].unique()) # apenas duas categorias (t/f)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['T3 measured'].value_counts())

print("Frequência relativa (%):")
print(base['T3 measured'].value_counts(normalize=True) * 100)  # A maioria dos pacientes, quase 80%, tiveram o T3 medido

# Correção do tipo de dado
print("Tipo original:", base['T3 measured'].dtype)
base['T3 measured'] = base['T3 measured'].astype('category')
print("Tipo após conversão:", base['T3 measured'].dtype)

# TRATAMENTO DA VARIÁVEL T3
print(base['T3'].describe()) # Valores de média e mediana bem próximas, indica normalidade na distribuição

# Identificação de valores extremos
# 10 menores valores de T3
print("Menores valores:")
print(base['T3'].nsmallest(10))

# 10 maiores valores de T3
print("Maiores valores:")
print(base['T3'].nlargest(10))

# Identificação de outliers pelo método IQR
coluna = 'T3'
Q1 = base[coluna].quantile(0.25)
Q3 = base[coluna].quantile(0.75)
IQR = Q3 - Q1
limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Limite inferior:", limite_inferior)
print("Limite superior:", limite_superior)

# Identificação dos outliers
outliers = base[
    (base[coluna] < limite_inferior) |
    (base[coluna] > limite_superior)
]

print("Número de outliers:", len(outliers))
print(outliers)

# O método IQR identificou 456 outliers
# mas, como em outras variáveis, os valores parecem plausíveis e não representam erros de digitação

# # Análise da distribuição
# # Boxplot
plt.figure(figsize=(8, 5))
plt.boxplot(base['T3'])
plt.title('Boxplot - T3')
plt.ylabel('Valor de T3')
plt.show()

# Histograma
plt.figure(figsize=(8, 5))
plt.hist(base['T3'], bins=20, edgecolor='black')
plt.xlabel('T3')
plt.ylabel('Frequência')
plt.title('Distribuição dos valores de T3 dos pacientes')
plt.show()

# TRATAMENTO DA VARIÁVEL TT4 MEASURED
print(base['TT4 measured'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['TT4 measured'].unique()) # apenas duas categorias (t/f)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['TT4 measured'].value_counts())

print("Frequência relativa (%):")
print(base['TT4 measured'].value_counts(normalize=True) * 100)  # A maioria dos pacientes, quase 94%%, tiveram o TT4 medido

# Correção do tipo de dado
print("Tipo original:", base['TT4 measured'].dtype)
base['TT4 measured'] = base['TT4 measured'].astype('category')
print("Tipo após conversão:", base['TT4 measured'].dtype)

# TRATAMENTO DA VARIÁVEL TT4
print(base['TT4'].describe()) # valores de média e mediana próximos

# Identificação de valores extremos
# 10 menores valores de TT4
print("Menores valores:")
print(base['TT4'].nsmallest(10))

# 10 maiores valores de TT4
print("Maiores valores:")
print(base['TT4'].nlargest(10))

# Identificação de outliers pelo método IQR
coluna = 'TT4'
Q1 = base[coluna].quantile(0.25)
Q3 = base[coluna].quantile(0.75)
IQR = Q3 - Q1
limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Limite inferior:", limite_inferior)
print("Limite superior:", limite_superior)

# Identificação dos outliers
outliers = base[
    (base[coluna] < limite_inferior) |
    (base[coluna] > limite_superior)
]

print("Número de outliers:", len(outliers))
print(outliers)

# Foram identificados 215 outliers através do iqr, mas, analisando esses valores, eles também parecem
# plausíveis.

# Análise da distribuição
# Boxplot
plt.figure(figsize=(8, 5))
plt.boxplot(base['TT4'])
plt.title('Boxplot - TT4')
plt.ylabel('Valor de TT4')
plt.show()

# Histograma
plt.figure(figsize=(8, 5))
plt.hist(base['TT4'], bins=20, edgecolor='black')
plt.xlabel('TT4')
plt.ylabel('Frequência')
plt.title('Distribuição dos valores de TT4 dos pacientes')
plt.show()

# TRATAMENTO DA VARIÁVEL T4U MEASURED
print(base['T4U measured'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['T4U measured'].unique()) # apenas duas categorias (t/f)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['T4U measured'].value_counts())

print("Frequência relativa (%):")
print(base['T4U measured'].value_counts(normalize=True) * 100) # a maioria dos pacientes, quase 90%, teve o T4U medido

# Correção do tipo de dado
print("Tipo original:", base['T4U measured'].dtype)
base['T4U measured'] = base['T4U measured'].astype('category')
print("Tipo após conversão:", base['T4U measured'].dtype)

# TRATAMENTO DA VARIÁVEL T4U
print(base['T4U'].describe()) # média e mediana próximos

# Identificação de valores extremos
# 10 menores valores de T4U
print("Menores valores:")
print(base['T4U'].nsmallest(10))

# 10 maiores valores de T4U
print("Maiores valores:")
print(base['T4U'].nlargest(10))

# Identificação de outliers pelo método IQR
coluna = 'T4U'
Q1 = base[coluna].quantile(0.25)
Q3 = base[coluna].quantile(0.75)
IQR = Q3 - Q1
limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Limite inferior:", limite_inferior)
print("Limite superior:", limite_superior)

# Identificação dos outliers
outliers = base[
    (base[coluna] < limite_inferior) |
    (base[coluna] > limite_superior)
]

print("Número de outliers:", len(outliers))
print(outliers)

# 205 valores extremos identificados, mas também parecem valores plausíveis

# Análise da distribuição
# Boxplot
plt.figure(figsize=(8, 5))
plt.boxplot(base['T4U'])
plt.title('Boxplot - T4U')
plt.ylabel('Valor de T4U')
plt.show()

# Histograma
plt.figure(figsize=(8, 5))
plt.hist(base['T4U'], bins=20, edgecolor='black')
plt.xlabel('T4U')
plt.ylabel('Frequência')
plt.title('Distribuição dos valores de T4U dos pacientes')
plt.show() # valores mais concentrados em 1

# TRATAMENTO DA VARIÁVEL FTI MEASURED
print(base['FTI measured'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['FTI measured'].unique()) # apenas duas categorias (t/f)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['FTI measured'].value_counts())

print("Frequência relativa (%):")
print(base['FTI measured'].value_counts(normalize=True) * 100) # a maior parte dos pacientes, quase 90% dos pacietes teve o FTI medido

# Correção do tipo de dado
print("Tipo original:", base['FTI measured'].dtype)
base['FTI measured'] = base['FTI measured'].astype('category')
print("Tipo após conversão:", base['FTI measured'].dtype)

# TRATAMENTO DA VARIÁVEL FTI
print(base['FTI'].describe()) # média e mediana próximos

# Identificação de valores extremos
# 10 menores valores de FTI
print("Menores valores:")
print(base['FTI'].nsmallest(10))

# 10 maiores valores de FTI
print("Maiores valores:")
print(base['FTI'].nlargest(10))

# Identificação de outliers pelo método IQR
coluna = 'FTI'
Q1 = base[coluna].quantile(0.25)
Q3 = base[coluna].quantile(0.75)
IQR = Q3 - Q1
limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Limite inferior:", limite_inferior)
print("Limite superior:", limite_superior)

# Identificação dos outliers
outliers = base[
    (base[coluna] < limite_inferior) |
    (base[coluna] > limite_superior)
]

print("Número de outliers:", len(outliers))
print(outliers)

# 277 valores extremos identificados, mas não serão removidos porque fazem sentido nessa base de dados

# Análise da distribuição
# Boxplot
plt.figure(figsize=(8, 5))
plt.boxplot(base['FTI'])
plt.title('Boxplot - FTI')
plt.ylabel('Valor de FTI')
plt.show()

# Histograma
plt.figure(figsize=(8, 5))
plt.hist(base['FTI'], bins=20, edgecolor='black')
plt.xlabel('FTI')
plt.ylabel('Frequência')
plt.title('Distribuição dos valores de FTI dos pacientes')
plt.show() # a maior parte dos valores se concentra em cerca de 100

# TRATAMENTO DA VARIÁVEL REFERRAL SOURCE
print(base['referral source'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['referral source'].unique()) # 5 categorias identificadas, essas categorias são relacionadas com a origem do encaminhamento do paciente

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['referral source'].value_counts())

print("Frequência relativa (%):")
print(base['referral source'].value_counts(normalize=True) * 100) # a maior parte dos pacientes estão na categoria 'other' (~58%)

# Correção do tipo de dado
print("Tipo original:", base['referral source'].dtype)
base['referral source'] = base['referral source'].astype('category')
print("Tipo após conversão:", base['referral source'].dtype)

# TRATAMENTO DA VARIÁVEL BINARYCLASS
# Essa variável epresenta a classificação diagnóstica do paciente, sendo a variável-alvo. Indica se o paciente possui
# ou não hipertireoidismo. P (positive) e N (negative).
print(base['binaryClass'].describe())

# Identificação de categorias existentes
print("Categorias encontradas: ")
print(base['binaryClass'].unique()) # duas categorias identificadas (p/n)

# Análise de frequência por categoria
print("Frequência absoluta:")
print(base['binaryClass'].value_counts())

print("Frequência relativa (%):")
print(base['binaryClass'].value_counts(normalize=True) * 100) # a maior parte dos pacientes tem resultado positivo para hipertireoidismo

# Correção do tipo de dado
print("Tipo original:", base['binaryClass'].dtype)
base['binaryClass'] = base['binaryClass'].astype('category')
print("Tipo após conversão:", base['binaryClass'].dtype)

# A análise da variável-alvo (binaryClass) identificou um desbalanceamento entre as classes, com 92% de resultados
# positivos (P) e 8% negativos (N). Essa distribuição pode favorecer a classe majoritária, dificultando a identificação
# dos casos negativos. Considerando o objetivo de prever o hipertireoidismo, será priorizada a sensibilidade (recall),
# sem desconsiderar a capacidade de identificação dos negativos. Para isso, serão testadas técnicas de balanceamento e
# comparados os resultados dos modelos.

# PARTE 3. INVESTIGANDO A RELAÇÃO ENTRE AS VARIÁVEIS
# CODIFICAÇÃO DAS VARIÁVEIS CATEGÓRICAS

# Codificação das variáveis binárias
variaveis_binarias = ['on thyroxine', 'query on thyroxine', 'on antithyroid medication', 'sick', 'pregnant', 'thyroid surgery',
    'I131 treatment', 'query hypothyroid', 'query hyperthyroid', 'lithium', 'goitre', 'tumor', 'hypopituitary', 'psych',
    'TSH measured', 'T3 measured', 'TT4 measured', 'T4U measured', 'FTI measured']

base[variaveis_binarias] = (base[variaveis_binarias].astype('string').replace({'t': 1, 'f': 0}).astype('Int64'))

# Codificação da variável sex
base['sex'] = (base['sex'].astype('string').replace({'F': 0, 'M': 1}).astype('Int64'))

# Codificação da variável target binaryClass
base['binaryClass'] = (base['binaryClass'].astype('string').replace({'P': 1, 'N': 0}).astype('Int64'))

# One-Hot Encoding da variável referral source
base = pd.get_dummies(base, columns=['referral source'], dtype=int)

# Verificação das alterações
print("Tipos de dados após a codificação:")
print(base.dtypes)

print("Primeiras linhas da base: ")
print(base.head())

# MATRIZ DE CORRELAÇÃO
correlacao_target = base.corr(numeric_only=True)['binaryClass'].drop('binaryClass')
correlacao_target = correlacao_target.sort_values(ascending=False)
plt.figure(figsize=(10, 12))
sns.barplot(x=correlacao_target.values, y=correlacao_target.index)
plt.title('Correlação das variáveis com o diagnóstico de hipertireoidismo')
plt.xlabel('Coeficiente de correlação de Pearson')
plt.ylabel('Variáveis')
plt.axvline(x=0, color='black', linewidth=0.8)
plt.tight_layout()
plt.show()

# As variáveis com maior correlação positiva com o diagnóstico positivo são: FTI (0,3), TT4 (0,29), T3 (0,18) e on thyroxine (0,08).
# Isso indica que a presença dessas condições tendem a estar associados a uma maior frequência de diagnósticos positivos
# na base. FTI, TT4 e T3 são exames relacionados aos hormônios tireoidianos, suas associações com o diagnóstico são biologicamente
# plausíveis

# As principais correlações negativas são TSH (-0,43), TSH measured (-0,10), query hypothyroid (-0,09) e TT4 measured (-0,05).
# A variável TSH apresenta uma correlação negativa forte em comparação às demais, isso sugere que valores mais elevados de TSH
# tendem a estar associados a diagnósticos negativos para hipertireoidismo, e valores mais baixos tendem a estar associados
# a diagnósticos positivos. Essa relação também é coerente com a fisiologia da tireoide.

# A correlação não indica causalidade nem significância estatística

# Investigando as variáveis mais correlacionadas
# Variáveis de interesse
variaveis = ['TSH', 'FTI', 'TT4', 'T3']

# Criando a figura
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for variavel, ax in zip(variaveis, axes.flatten()):
    sns.boxplot(
        data=base,
        x='binaryClass',
        y=variavel,
        order=[0, 1],
        ax=ax
    )
    ax.set_title(f'Distribuição de {variavel} por diagnóstico')
    ax.set_xlabel('Diagnóstico (0 = N; 1 = P)')
    ax.set_ylabel(variavel)
plt.tight_layout()
plt.show()

# Os pacientes com diagnóstico positivo de hipertireoidismo apresentaram valores mais baixos de TSH e medianas
# mais elevadas de FTI, TT4 e T3, padrões compatíveis com as correlações observadas anteriormente. Destaca-se a
# diferença na distribuição de TSH entre os grupos, enquanto T3 apresentou maior sobreposição. Também foram identificados
# numerosos valores extremos, especialmente nos pacientes positivos para hipertireoidismo, os quais serão considerados
# nas etapas posteriores de análise.

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for variavel, ax in zip(variaveis, axes.flatten()):
    sns.histplot(
        data=base,
        x=variavel,
        hue='binaryClass',
        hue_order=[0, 1],
        bins=30,
        kde=True,
        stat='density',
        common_norm=False,
        ax=ax
    )

    # Personalização da legenda
    legenda = ax.get_legend()
    legenda.set_title('Diagnóstico')
    for texto, rotulo in zip(legenda.texts, ['Negativo', 'Positivo']):
        texto.set_text(rotulo)

    ax.set_title(f'Distribuição de {variavel} por diagnóstico')
    ax.set_xlabel(variavel)
    ax.set_ylabel('Densidade')

plt.tight_layout()
plt.show()

# O TSH apresentou a distinção visual mais expressiva, com maior concentração de valores baixos entre os pacientes
# positivos para hipertireoidismo. FTI e TT4 demonstraram maior concentração de valores elevados nesse grupo, enquanto
# T3 apresentou maior sobreposição entre as distribuições. De modo geral, os resultados reforçam os padrões
# identificados na matriz de correlação, destacando possíveis associações entre os níveis hormonais e o diagnóstico.
# Também foram observadas distribuições assimétricas e a presença de valores extremos, aspectos relevantes para as
# etapas posteriores de análise e modelagem.

# MANN-WHITNEY
from scipy.stats import mannwhitneyu

# Variáveis de interesse
variaveis = ['TSH', 'FTI', 'TT4', 'T3']

# Comparação entre os grupos
for variavel in variaveis:
    grupo_N = base.loc[base['binaryClass'] == 0, variavel].dropna()
    grupo_P = base.loc[base['binaryClass'] == 1, variavel].dropna()
    # Teste de Mann-Whitney
    estatistica, p_valor = mannwhitneyu(grupo_N, grupo_P, alternative='two-sided')

    print(f'\nVariável: {variavel}')
    print(f'Mediana - Negativos: {grupo_N.median():.2f}')
    print(f'Mediana - Positivos: {grupo_P.median():.2f}')
    print(f'Estatística U: {estatistica:.2f}')
    print(f'p-valor: {p_valor:.5f}')

# A aplicação do teste de Mann-Whitney evidenciou diferenças estatisticamente significativas nas distribuições
# de TSH, FTI, TT4 e T3 entre os pacientes com diagnósticos positivo e negativo para hipertireoidismo (p < 0,05).
# O TSH apresentou medianas de 12,00 e 1,40 nos grupos negativo e positivo, respectivamente, indicando valores
# inferiores entre os pacientes positivos. Em contrapartida, FTI, TT4 e T3 apresentaram medianas superiores no
# grupo positivo. Esses resultados reforçam as associações identificadas nas análises gráficas e sugerem que os
# exames laboratoriais investigados apresentam relação com a classificação diagnóstica.

# CONSOLIDAÇÃO DOS PRINCIPAIS INSIGHTS DA ANÁLISE EXPLORATÓRIA
# A análise exploratória permitiu identificar padrões importantes na distribuição dos dados e na relação entre as
# variáveis e o diagnóstico de hipertireoidismo. Observou-se um forte desbalanceamento da variável-alvo: dos 3.772
# pacientes, 3.481 (92,3%) apresentaram diagnóstico positivo e 291 (7,7%) diagnóstico negativo. Essa diferença indica
# a predominância de uma classe, tornando importante avaliar os modelos por meio de métricas como precision, recall e
# F1-score, e não apenas pela acurácia.

# Em relação ao perfil demográfico, a distribuição da idade foi semelhante entre os grupos positivo e negativo,
# com medianas próximas de 54 e 55 anos, respectivamente. As faixas etárias também apresentaram ampla sobreposição,
# indicando que a idade, isoladamente, não diferencia expressivamente os diagnósticos. Quanto ao sexo, a proporção
# de resultados positivos foi elevada tanto entre mulheres quanto entre homens, com uma diferença visual
# discreta em favor do grupo masculino. Portanto, não foi observada uma diferença demográfica expressiva entre os grupos.

# A análise dos exames laboratoriais revelou padrões mais evidentes. Os pacientes com diagnóstico positivo
# apresentaram, em geral, valores menores de TSH e valores mais elevados de TT4, FTI e T3. O TSH apresentou a
# distinção visual mais expressiva entre os grupos, enquanto T3 demonstrou maior sobreposição nas distribuições.
# Esses padrões também foram observados nos gráficos de distribuição e são compatíveis com as alterações hormonais
# associadas ao hipertireoidismo.

# Para verificar se as diferenças observadas eram estatisticamente significativas, foi aplicado o teste não
# paramétrico de Mann-Whitney. Os resultados identificaram diferenças significativas nas distribuições de TSH, T3, TT4
# e FTI entre os grupos positivo e negativo (p menor que 0,05). O TSH apresentou mediana de 12,00 no grupo negativo e
# 1,40 no positivo. Já FTI, TT4 e T3 apresentaram medianas superiores no grupo positivo, reforçando os padrões
# identificados nos gráficos.

# Também foram observadas distribuições assimétricas e presença de valores extremos, principalmente nos
# laboratoriais. A identificação dos outliers foi realizada pelo método do intervalo interquartil (IQR). Após analisar
# os valores encontrados, optou-se por preservá-los, pois apresentavam valores plausíveis no contexto das alterações
# da função tireoidiana, sem evidências claras de erros de registro. A remoção desses dados poderia eliminar informações
# relevantes sobre pacientes com alterações hormonais mais acentuadas.

# OBS: O plot com os gráficos estão no final do script

# SEPARANDO AS VARIÁVEIS EM X E Y
from sklearn.model_selection import train_test_split

# Preparando a base sem utilizar os valores imputados durante a análise exploratória
# Conversão das variáveis numéricas
variaveis_numericas = ['age', 'TSH', 'T3', 'TT4', 'T4U', 'FTI']
for variavel in variaveis_numericas:
    base_modelagem[variavel] = pd.to_numeric(base_modelagem[variavel], errors='coerce')

# Removendo variáveis sem informação útil
base_modelagem = base_modelagem.drop(columns=['TBG', 'TBG measured'])

# Codificação das variáveis binárias
variaveis_binarias = ['on thyroxine', 'query on thyroxine', 'on antithyroid medication', 'sick', 'pregnant', 'thyroid surgery',
    'I131 treatment', 'query hypothyroid', 'query hyperthyroid', 'lithium', 'goitre', 'tumor', 'hypopituitary', 'psych',
    'TSH measured', 'T3 measured', 'TT4 measured', 'T4U measured', 'FTI measured']
base_modelagem[variaveis_binarias] = (base_modelagem[variaveis_binarias].astype('string').replace({'t': 1, 'f': 0}).astype('Int64'))

# Codificação da variável sex
base_modelagem['sex'] = (base_modelagem['sex'].astype('string').replace({'F': 0, 'M': 1}).astype('Int64'))

# Codificação da variável target binaryClass
base_modelagem['binaryClass'] = (base_modelagem['binaryClass'].astype('string').replace({'P': 1, 'N': 0}).astype('Int64'))

# Separando variáveis preditoras (X) e variável-alvo (y)
X = base_modelagem.drop(columns=['binaryClass'])
y = base_modelagem['binaryClass']

# Divisão da base: 80% treino e 20% teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# Conferindo as dimensões dos conjuntos
print("Treino:", X_train.shape)
print("Teste:", X_test.shape)

# Conferindo a distribuição da variável-alvo
print("\nDistribuição no treino:")
print(y_train.value_counts(normalize=True) * 100)

print("\nDistribuição no teste:")
print(y_test.value_counts(normalize=True) * 100)

# PADRONIZAÇÃO DAS VARIÁVEIS NUMÉRICAS
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Seleção das variáveis contínuas
variaveis_numericas = ['age', 'TSH', 'T3', 'TT4', 'T4U', 'FTI']

# Preparação das variáveis numéricas: imputação pela mediana e padronização
pipeline_numericas = Pipeline([('imputacao', SimpleImputer(strategy='median')), ('padronizacao', StandardScaler())])

# Preparação da variável referral source: imputação e One-Hot Encoding
pipeline_categoricas = Pipeline([('imputacao', SimpleImputer(strategy='most_frequent')),
    ('codificacao', OneHotEncoder(handle_unknown='ignore'))])

# Preparação das demais variáveis: imputação pela categoria/valor mais frequente
variavel_categorica = ['referral source']
variaveis_binarias_modelo = [coluna for coluna in X_train.columns if coluna not in variaveis_numericas + variavel_categorica]
preprocessador = ColumnTransformer(transformers=[('numericas', pipeline_numericas, variaveis_numericas),
    ('categorica', pipeline_categoricas, variavel_categorica),
    ('demais', SimpleImputer(strategy='most_frequent'), variaveis_binarias_modelo)])

# O preprocessador será ajustado dentro de cada treinamento, inclusive em cada fold da validação cruzada.
# Assim, medianas, modas e parâmetros de padronização não utilizarão informações da base de teste.

# Conferindo os valores ausentes antes do treinamento
print("Valores ausentes no treino:")
print(X_train.isnull().sum())
print("\nValores ausentes no teste:")
print(X_test.isnull().sum())

# SALVANDO AS BASES DE TREINO E TESTE
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)

# CONSTRUÇÃO DE MODELOS

# MODELO 1. -----------------------
# REGRESSÃO LOGÍSTICA -------------
# ---------------------------------

from sklearn.linear_model import LogisticRegression

# Instanciando o modelo
modelo_rl = Pipeline([('preprocessador', preprocessador), ('modelo', LogisticRegression(random_state=42, max_iter=1000))])

# Treinamento do modelo
modelo_rl.fit(X_train, y_train)

# Fazendo previsões
y_pred = modelo_rl.predict(X_test)

# Avaliação do modelo
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, classification_report)

# MATRIZ DE CONFUSÃO
matriz_confusao = confusion_matrix(y_test, y_pred)

print("Matriz de Confusão:")
print(matriz_confusao)

# O modelo apresentou uma taxa de falsos negativos de aproximadamente 0,43% entre os pacientes positivos.

# MÉTRICAS DE AVALIAÇÃO
acuracia = accuracy_score(y_test, y_pred)
precisao = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nMétricas de Avaliação:")
print(f"Acurácia: {acuracia:.4f}")
print(f"Precisão: {precisao:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")

# Interpretação:
# A Regressão Logística apresentou bom desempenho na classificação dos pacientes, alcançando acurácia de 96,03%,
# precisão de 96,26%, recall de 99,57% e F1-score de 97,88%. O elevado recall indica que o modelo identificou
# corretamente 99,57% dos pacientes pertencentes à classe positiva, apresentando apenas três falsos negativos.
# Mas observou-se menor capacidade de identificação da classe negativa, com 27 falsos positivos. Esse resultado
# evidencia uma tendência do modelo em classificar os pacientes como positivos, possivelmente influenciada pelo
# desbalanceamento das classes presente na base de dados.

# CURVA ROC E AUC
from sklearn.metrics import roc_curve, roc_auc_score

# Probabilidades previstas para a classe positiva
y_prob = modelo_rl.predict_proba(X_test)[:, 1]

# Cálculo da curva ROC
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

# Cálculo da AUC
auc = roc_auc_score(y_test, y_prob)

print(f"AUC: {auc:.4f}")

# Construção do gráfico
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'Regressão Logística (AUC = {auc:.4f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')

plt.xlabel('Taxa de Falsos Positivos (FPR)')
plt.ylabel('Taxa de Verdadeiros Positivos (TPR)')
plt.title('Curva ROC - Regressão Logística')
plt.legend()
plt.show()

# O gráfico da curva ROC indica que o modelo apresenta uma alta capacidade de distinguir pacientes positivos e negativos
# E o valor de AUC de 0,9877 mostra que o modelo possui boa capacidade de discriminação entre as classes

# Relatório de classificação
relatorio = classification_report(y_test, y_pred, target_names=['Negativo', 'Positivo'])

print("Relatório de Classificação:")
print(relatorio)

# O relatório de classificação mostra que o modelo tem elevado desempenho na identificação de pacientes positivos, com precisão
# de 0,96, recall de aproximadamente 1, e f 1 score de 0,98. Mas, para a classe negativa, o recall foi de 0,53 e o f1 score
# foi de 0,67, evidenciando uma menor capacidade de identificação dos pacientes negativos.
# Isso significa que o modelo tem uma tendência a classificar pacientes que são realmente negativos como positivos

# MELHORANDO O MODELO
# MODELO 2. ----------------------------
# REG. LOGÍSTICA + CROSS VALIDATION ----
# --------------------------------------

from sklearn.model_selection import StratifiedKFold, cross_validate

# Configuração do Stratified K-Fold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Instanciando o modelo
modelo_rl_cv = Pipeline([('preprocessador', preprocessador), ('modelo', LogisticRegression(random_state=42, max_iter=1000))])

# Métricas de avaliação
metricas = {'accuracy': 'accuracy', 'precision': 'precision', 'recall': 'recall', 'f1': 'f1', 'roc_auc': 'roc_auc'}

# Executando a Cross-Validation
resultados_cv = cross_validate(modelo_rl_cv, X_train, y_train, cv=cv, scoring=metricas)

# Resultados
print("Resultados da Cross-Validation:")
for metrica in metricas:
    valores = resultados_cv[f'test_{metrica}']
    print(f"{metrica}: {valores.mean():.4f} ± {valores.std():.4f}")

# A validação cruzada, realizada pelo método Stratified K-Fold com cinco partições,
# apresentou resultados consistentes para a Regressão Logística, com acurácia média de 95,79%, precisão de 95,99%,
# recall de 99,60%, f1-score de 97,76% e AUC de 97,95%. Os baixos desvios padrão observados indicam relativa
# estabilidade do modelo entre as diferentes partições dos dados, especialmente para o recall,
# demonstrando sua elevada capacidade de identificação dos pacientes positivos. Esses resultados reforçam
# o bom desempenho inicial da Regressão Logística, embora a avaliação da classe negativa ainda mereça atenção
# devido ao desbalanceamento da base de dados.

# MODELO 3. ----------------------------------------------------
# REG. LOGÍSTICA + CROSS VALIDATION + AJUSTE HIPERPARÂMETROS ---
# --------------------------------------------------------------

# Obs.: A imputação e a padronização precisam ocorrer dentro do pipeline.
# Assim, em cada fold da validação cruzada, os parâmetros serão calculados apenas com a parte usada para treinamento.
# A base de teste também permanecerá separada até a avaliação final.

# PREPARAÇÃO DAS BASES PARA O GRIDSEARCHCV

X = base_modelagem.drop(columns=['binaryClass'])
y = base_modelagem['binaryClass']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# PIPELINE DE PADRONIZAÇÃO E REGRESSÃO LOGÍSTICA
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV

variaveis_numericas = ['age', 'TSH', 'T3', 'TT4', 'T4U', 'FTI']

pipeline_rl = Pipeline([('preprocessador', preprocessador), ('modelo', LogisticRegression(random_state=42, max_iter=1000))])

# DEFININDO HIPERPARÂMETROS
parametros = {'modelo__C': [0.01, 0.1, 1, 10, 100], 'modelo__class_weight': [None, 'balanced']}

# GRIDSEARCHCV - REGRESSÃO LOGÍSTICA
grid_rl = GridSearchCV(estimator=pipeline_rl, param_grid=parametros, scoring='recall', cv=cv, n_jobs=-1, refit=True)

# Treinamento e busca dos melhores parâmetros
grid_rl.fit(X_train, y_train)

# MELHORES HIPERPARÂMETROS
print("Melhores hiperparâmetros:")
print(grid_rl.best_params_)

print("\nMelhor Recall médio:")
print(grid_rl.best_score_)

# AVALIAÇÃO DO MODELO OTIMIZADO
modelo_otimizado = grid_rl.best_estimator_
y_pred_otimizado = modelo_otimizado.predict(X_test)

print("Matriz de Confusão:")
print(confusion_matrix(y_test, y_pred_otimizado))

print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred_otimizado, target_names=['Negativo', 'Positivo']))

# O modelo de regressão logística apresenta um desempenho muito bom na identificação da classe positiva, com recall
# de aproximadamente 100%. Isso significa que praticamente todos os indivíduos pertencentes a essa classe foram
# identificados corretamente.
# Entretanto, o modelo apresenta dificuldade na identificação da classe negativa, com recall de apenas 22%.
# Isso indica que ele tende a classificar indivíduos negativos como positivos, gerando uma quantidade considerável
# de falsos positivos. Apesar da acurácia ser alta (94%), ela não é suficiente para afirmar que o modelo apresenta
# bom desempenho. O recall da classe negativa e f1 macro mostram que existe uma limitação na capacidade de discriminação
# entre as duas classes.

# MODELO 4. -----------------------------------------------------
# REG. LOGÍSTICA + CV + AJUSTE HIPERPARÂMETOS + BALANCEAMENTO ---
# ---------------------------------------------------------------

# Utilizando o mesmo preprocessador com imputação e padronização dentro do pipeline
# Pipeline com regressão logística balanceada
pipeline_rl_balanceado = Pipeline([('preprocessador', preprocessador), ('modelo', LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'))])

# Hiperparâmetros
parametros_balanceado = {'modelo__C': [0.01, 0.1, 1, 10, 100]}

# Validação cruzada estratificada
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# GridSearchCV
grid_balanceado = GridSearchCV(estimator=pipeline_rl_balanceado, param_grid=parametros_balanceado, scoring='f1_macro', cv=cv, n_jobs=-1, refit=True)

# Treinamento
grid_balanceado.fit(X_train, y_train)

print("Melhores hiperparâmetros:")
print(grid_balanceado.best_params_)
print("\nMelhor F1 macro médio:")
print(grid_balanceado.best_score_)

# Melhor modelo
modelo_balanceado = grid_balanceado.best_estimator_

# Previsões
y_pred_balanceado = modelo_balanceado.predict(X_test)

# Matriz de confusão
print("Matriz de Confusão:")
print(confusion_matrix(y_test, y_pred_balanceado))

# Relatório de classificação
print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred_balanceado, target_names=['Negativo', 'Positivo']))

# A regressão logística com validação cruzada, otimização de hiperparâmetros e balanceamento das classes apresentou uma
# melhora expressiva em relação ao modelo sem balanceamento. O F1 macro médio obtido durante a validação cruzada foi
# de 0,9029, indicando um bom equilíbrio entre precision e recall para ambas as classes.
# Na avaliação com os dados de teste, o modelo alcançou acurácia de 98%. Para a classe negativa, apresentou recall de
# 98% e F1-score de 0,88, demonstrando uma melhora significativa na identificação dos indivíduos pertencentes a
# essa categoria. Para a classe positiva, obteve recall de 98% e F1-score de 0,99, mantendo um desempenho excelente.
# A matriz de confusão apresentou 57 verdadeiros negativos, 682 verdadeiros positivos, 1 falso positivo e 15 falsos
# negativos. Dessa forma, observa-se que o balanceamento contribuiu para reduzir a tendência do modelo de favorecer
# a classe majoritária, proporcionando classificações mais equilibradas. Entre as versões de regressão logística avaliadas,
# essa apresentou o melhor equilíbrio entre as classes.

# MODELO 5. ------------------------------
# RANDOM FOREST --------------------------
# ----------------------------------------

from sklearn.ensemble import RandomForestClassifier

# Instanciando o modelo
modelo_rf = Pipeline([('preprocessador', preprocessador), ('modelo', RandomForestClassifier(random_state=42))])

# Treinando o modelo
modelo_rf.fit(X_train, y_train)

# Fazendo previsões
y_pred_rf = modelo_rf.predict(X_test)

# Avaliação do modelo
# Matriz de confusão
matriz_confusao_rf = confusion_matrix(y_test, y_pred_rf)

print("Matriz de confusão Random Forest: ")
print(matriz_confusao_rf)

# Métricas de avaliação
acuracia_rf = accuracy_score(y_test, y_pred_rf)
precisao_rf = precision_score(y_test, y_pred_rf)
recall_rf = recall_score(y_test, y_pred_rf)
f1_rf = f1_score(y_test, y_pred_rf)

print("\nMétricas de Avaliação:")
print(f"Acurácia: {acuracia_rf:.4f}")
print(f"Precisão: {precisao_rf:.4f}")
print(f"Recall: {recall_rf:.4f}")
print(f"F1-score: {f1_rf:.4f}")

# RELATÓRIO DE CLASSIFICAÇÃO
relatorio_rf = classification_report(y_test, y_pred_rf, target_names=['Negativo', 'Positivo'])

print("\nRelatório de Classificação - Random Forest:")
print(relatorio_rf)

# CURVA ROC E AUC
# Probabilidades previstas para a classe positiva
y_prob_rf = modelo_rf.predict_proba(X_test)[:, 1]

# Cálculo da AUC
auc_rf = roc_auc_score(y_test, y_prob_rf)

print(f"AUC: {auc_rf:.4f}")

# Construção do gráfico
fpr_rf, tpr_rf, thresholds_rf = roc_curve(y_test, y_prob_rf)
plt.figure(figsize=(8, 6))
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {auc_rf:.4f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel('Taxa de Falsos Positivos (FPR)')
plt.ylabel('Taxa de Verdadeiros Positivos (TPR)')
plt.title('Curva ROC - Random Forest')
plt.legend()
plt.show()

# O modelo Random Forest apresentou desempenho excelente na classificação dos indivíduos, alcançando acurácia de 99,74%,
# precisão de 100%, recall de 99,71% e F1-score de 99,86%. A matriz de confusão demonstrou que, dos 755 indivíduos avaliados,
# 753 foram classificados corretamente, sendo 58 verdadeiros negativos e 695 verdadeiros positivos. Foram observados
# apenas dois falsos negativos e nenhum falso positivo.

# O relatório de classificação também demonstrou resultados elevados para ambas as classes, com F1-score de 0,98 para
# a classe negativa e 1,00 para a classe positiva. Além disso, a área sob a curva ROC (AUC) foi de 0,9999,
# indicando uma capacidade de discriminação muito boa entre as classes.

# INVESTIGANDO A IMPORTÂNCIA DAS VARIÁVEIS

# Importância das variáveis
# Recuperando os nomes das variáveis após o pré-processamento
nomes_variaveis = modelo_rf.named_steps['preprocessador'].get_feature_names_out()

# Criando o DataFrame com as importâncias
importancias_rf = pd.DataFrame({'Variavel': nomes_variaveis, 'Importancia': modelo_rf.named_steps['modelo'].feature_importances_})

# Ordenando da maior para a menor importância
importancias_rf = importancias_rf.sort_values(by='Importancia', ascending=False)

# Exibindo as 15 variáveis mais importantes
print("15 variáveis mais importantes:")
print(importancias_rf.head(15))

# Gráfico
plt.figure(figsize=(10, 8))
plt.barh(importancias_rf.head(15)['Variavel'], importancias_rf.head(15)['Importancia'])
plt.xlabel('Importância')
plt.ylabel('Variáveis')
plt.title('Importância das Variáveis - Random Forest')
plt.gca().invert_yaxis()
plt.show()

# MODELO 6. --------------------------
# RANDOM FOREST + CROSS VALIDATION ---
# ------------------------------------

# Criação do modelo
modelo_rf_cv = Pipeline([('preprocessador', preprocessador), ('modelo', RandomForestClassifier(random_state=42))])

# Treinamento do modelo
modelo_rf_cv.fit(X_train, y_train)

# Configuração do Cross-Validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Métricas de avaliação
metricas = {'accuracy': 'accuracy', 'precision': 'precision', 'recall': 'recall', 'f1': 'f1', 'roc_auc': 'roc_auc'}

# Aplicação do Cross-Validation
resultados_cv = cross_validate(modelo_rf_cv, X_train, y_train, cv=cv, scoring=metricas)

# Resultados
for metrica in metricas:
    valores = resultados_cv[f'test_{metrica}']
    print(f'{metrica.upper()}: {valores.mean():.4f} ± {valores.std():.4f}')

# O modelo Random Forest, avaliado por meio de validação cruzada com cinco folds, apresentou desempenho elevado e
# consistente. Foram obtidas acurácia média de 99,30% (± 0,0032), precisão de 99,78% (± 0,0021), recall de 99,46%
# (± 0,0025), F1-score de 99,62% (± 0,0017) e AUC de 99,91% (± 0,0008). Os baixos desvios padrão observados indicam
# pouca variação entre as diferentes divisões dos dados, sugerindo estabilidade do modelo durante o processo de validação.

# MODELO 7. ----------------------------------------
# RANDOM FOREST + CV + AJUSTE DE HIPERPARÂMETOS ----
# --------------------------------------------------

# Criação do modelo Random Forest
modelo_rf_cv_hiper = Pipeline([('preprocessador', preprocessador), ('modelo', RandomForestClassifier(random_state=42))])

# Definição dos hiperparâmetros
parametros = {'modelo__n_estimators': [100, 200], 'modelo__max_depth': [None, 10, 20], 'modelo__min_samples_split': [2, 5], 'modelo__min_samples_leaf': [1, 2],
    'modelo__class_weight': [None, 'balanced']}

# Configuração da validação cruzada
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Ajuste de hiperparâmetros
grid_search_rf_cv_hiper = GridSearchCV(estimator=modelo_rf_cv_hiper, param_grid=parametros, scoring='f1', cv=cv, n_jobs=-1,
    verbose=1)

# Treinamento e busca dos melhores parâmetros
grid_search_rf_cv_hiper.fit(X_train, y_train)

# Melhores hiperparâmetros
print("Melhores hiperparâmetros:")
print(grid_search_rf_cv_hiper.best_params_)

# Melhor F1-score médio
print("\nMelhor F1-score médio:")
print(grid_search_rf_cv_hiper.best_score_)

# Melhor modelo encontrado
melhor_rf_cv_hiper = grid_search_rf_cv_hiper.best_estimator_

# Previsões na base de teste
y_pred_rf_cv_hiper = melhor_rf_cv_hiper.predict(X_test)

# Matriz de confusão
print("Matriz de Confusão:")
print(confusion_matrix(y_test, y_pred_rf_cv_hiper))

# Acurácia
print("\nAcurácia:")
print(accuracy_score(y_test, y_pred_rf_cv_hiper))

# Relatório de classificação
print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred_rf_cv_hiper,
    target_names=['Negativo', 'Positivo']))

# O modelo Random Forest com otimização de hiperparâmetros e validação cruzada apresentou desempenho excelente,
# alcançando F1-score médio de 0,99676 durante o processo de validação. A combinação selecionada pelo GridSearchCV
# foi composta por class_weight=None, max_depth=10, min_samples_leaf=1, min_samples_split=5 e n_estimators=200.
# Na avaliação do conjunto de teste, o modelo obteve acurácia de 99,74%, precisão de 100%, recall de aproximadamente
# 99,71% e F1-score de 99,86%. A matriz de confusão demonstrou 58 verdadeiros negativos, 695 verdadeiros positivos,
# nenhum falso positivo e apenas dois falsos negativos.
# Os resultados indicam que o modelo apresentou excelente capacidade de classificação, mantendo desempenho elevado
# tanto para a classe negativa quanto para a positiva. Em comparação com a versão anterior do Random Forest, as
# métricas do conjunto de teste permaneceram praticamente inalteradas, enquanto o F1-score médio da validação cruzada
# apresentou uma pequena melhora após a otimização dos hiperparâmetros.

# GRÁFICOS FINAIS
# Gráfico 1: Distribuição dos diagnósticos
# Preparação dos rótulos
base_graficos = base.copy()
base_graficos['Diagnóstico'] = base_graficos['binaryClass'].map({
    0: 'Negativo',
    1: 'Positivo'
})

# Gráfico
plt.figure(figsize=(8, 5))

ax = sns.countplot(
    data=base_graficos,
    x='Diagnóstico',
    hue='Diagnóstico'
)
plt.title('Distribuição dos Diagnósticos', fontsize=14)
plt.xlabel('Diagnóstico')
plt.ylabel('Número de Pacientes')

# Valores sobre as barras
for barra in ax.patches:
    altura = barra.get_height()
    ax.annotate(
        f'{int(altura)}',
        (barra.get_x() + barra.get_width() / 2, altura),
        ha='center',
        va='bottom'
    )
plt.tight_layout()
plt.show()

# O gráfico evidencia um forte desbalanceamento na variável alvo, com mais pacientes positivos. Essa predominância indica que os
# diagnósticos não estão distribuídos de maneira equilibrada. Por isso, a avaliação do desempenho não deve considerar apenas acurácia

# Gráfico 2.
plt.figure(figsize=(8, 5))
sns.boxplot(data=base_graficos, x='Diagnóstico', y='age', hue='Diagnóstico')
plt.title('Distribuição da Idade por Diagnóstico', fontsize=14)
plt.xlabel('Diagnóstico')
plt.ylabel('Idade (anos)')
plt.tight_layout()
plt.show()

# A idade apresenta distribuições semelhantes entre pacientes positivos e negativos, sugerindo que, isoladamente,
# não diferencia visualmente os grupos de forma expressiva.Isso não significa que a idade não tenha relevância para
# o modelo, mas indica que sua relação com o diagnóstico parece menos evidente do que a observada nas variáveis laboratoriais.

# Gráfico 3.
base_graficos['sex'] = base_graficos['sex'].map({0: 'Feminino', 1: 'Masculino'})

# Tabela de proporções
tabela_sexo = pd.crosstab(base_graficos['sex'], base_graficos['Diagnóstico'], normalize='index') * 100

# Gráfico
tabela_sexo.plot(kind='bar', stacked=True, figsize=(8, 5))
plt.title('Proporção dos Diagnósticos por Sexo', fontsize=14)
plt.xlabel('Sexo')
plt.ylabel('Percentual de Pacientes (%)')
plt.legend(title='Diagnóstico')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# O gráfico mostra que a proporção de diagnósticos positivos é elevada tanto entre mulheres quanto entre homens.
# Visualmente, a proporção de pacientes positivos parece ligeiramente maior no grupo masculino, enquanto a proporção
# de negativos é um pouco maior no grupo feminino.

# Entretanto, essa diferença é relativamente pequena. Portanto, o gráfico não permite afirmar que o sexo esteja
# fortemente relacionado ao diagnóstico.

# Gráfico 4.
# Criar figura com três gráficos
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
variaveis = ['TSH', 'TT4', 'FTI']
for i, variavel in enumerate(variaveis):
    sns.boxplot(data=base_graficos, x='Diagnóstico', y=variavel, hue='Diagnóstico', ax=axes[i])
    axes[i].set_title(f'{variavel} por Diagnóstico')
    axes[i].set_xlabel('Diagnóstico')
    axes[i].set_ylabel(variavel)

    # Escala logarítmica para TSH
    if variavel == 'TSH':
        axes[i].set_yscale('log')

plt.tight_layout()
plt.show()

# De modo geral, os resultados mostram um padrão compatível com o esperado para o hipertireoidismo: redução dos níveis de TSH
# e aumento dos hormonios tireoidianos (TT4 e FTI).
# TSH: Observa-se uma diferença entre os grupos, com níveis de TSH menores nos indivíduos diagnostivados com hipertireoidismo.
# Isso é biologicamente coerente porque o aumento de hormônios da tireóide provoca um mecanismo de feedback negativo, reduzindo
# a secreção de TSH pela hipófise.

# TT4: Os indivíduos positivos para hipertireoidismo apresentam concentrações de TT4 levemente superiores às dos indivíduos negativos.
# Esse resultado é coerente com a fisiopatologia da doença, uma vez que o hipertireoidismo está associado ao aumento da
# produção e/ou liberação de hormônios tireoidianos.

# FTI: Assim como observado para TT4, o FTI apresenta valores levemente mais elevados no grupo positivo para hipertireoidismo.
# Isso reforça a tendência observada no gráfico anterior, indicando uma associação entre o diagnóstico positivo e o
# aumento dos níveis de hormônios tireoidianos.

# Gráfico 5. Importância das variáveis no RF
# Importância das variáveis
nomes_variaveis = modelo_rf.named_steps['preprocessador'].get_feature_names_out()

# Criando o DataFrame com as importâncias
importancias = pd.DataFrame({'Variável': nomes_variaveis, 'Importância': modelo_rf.named_steps['modelo'].feature_importances_})

# Gráfico
plt.figure(figsize=(10, 6))
sns.barplot(data=importancias, x='Importância', y='Variável', hue='Variável')
plt.title('As 10 Variáveis Mais Importantes no Random Forest', fontsize=14)
plt.xlabel('Importância')
plt.ylabel('Variável')
plt.tight_layout()
plt.show()

# O TSH apresentou a maior importância, quase 60%, destacando-se consideravelmente em relação às demais
# variáveis. Em seguida, aparecem TT4, com aproximadamente 10%, e FTI, também com cerca de 10%.
# As três variáveis laboratoriais somam mais de 70% da importância apresentada no gráfico. Isso evidencia o
# destaque dessas medidas para as decisões realizadas pelo Random Forest.
# Outras variáveis, como on thyroxine, T3, T4U e idade, também contribuíram para o modelo, porém com importâncias menores.
# Já sexo apresentou importância reduzida.
# Esses resultados são coerentes com a análise anterior, na qual TSH, TT4 e FTI apresentaram diferenças estatisticamente
# significativas entre os grupos. É importante destacar que a importância das variáveis indica sua contribuição para as
# decisões do modelo, mas não demonstra causalidade nem comprova, por si só, uma associação estatística.

# CONCLUSÕES E RECOMENDAÇÕES#
# A partir dos resultados obtidos, o Random Forest com validação cruzada e ajuste de hiperparâmetros foi escolhido como
# o modelo final do projeto, por apresentar o melhor equilíbrio entre as classes e um desempenho alto no diagnóstico.

# No conjunto de teste, o modelo alcançou acurácia de 99,74%, precisão de 100%, recall de 99,71% e F1-score de 99,86%.
# A matriz de confusão apresentou 58 verdadeiros negativos, 695 verdadeiros positivos, nenhum falso positivo e
# apenas dois falsos negativos. Além disso, o modelo obteve F1-score médio de aproximadamente 99,68% na validação cruzada.
# Embora o Random Forest sem ajuste tenha apresentado resultados iguais no conjunto de teste, a versão otimizada
# apresentou uma pequena melhora na validação cruzada, justificando sua escolha como recomendação final.

# A variável TSH foi a mais relevante, representando aproximadamente 57% da importância total, seguido por TT4 (11,2%)
# e FTI (10,3%). Juntas, essas três variáveis laboratoriais concentraram cerca de 77,5% da importância atribuída pelo
# modelo. Também contribuíram para as previsões variáveis como uso de tiroxina, T3, T4U e idade. Esses resultados são
# coerentes com a relevância dos indicadores hormonais na investigação do hipertireoidismo. Mas, a importância das
# variáveis não indica causalidade.

# Apesar do excelente desempenho, existem limitações. O modelo foi desenvolvido com uma base específica,
# e seus resultados podem não se repetir em outras populações. Também é necessário verificar se as variáveis
# laboratoriais não participam diretamente da definição do diagnóstico original, o que poderia superestimar o
# desempenho. Além disso, a ocorrência de dois falsos negativos demonstra que o modelo ainda pode deixar de
# identificar alguns indivíduos positivos.

# Como recomendação de negócio, propõe-se utilizar o Random Forest como ferramenta de apoio à triagem de pacientes,
# auxiliando na identificação de indivíduos que possam necessitar de investigação clínica adicional. Sua utilização
# poderia contribuir para a priorização de casos suspeitos e para a organização do fluxo de atendimento.
# Entretanto, o modelo não deve substituir a avaliação médica.

