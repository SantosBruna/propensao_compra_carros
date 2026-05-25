# 📊 Projeto: Propensão à Compra de Carros — XGBoost e SVM

## 📌 Sobre o Projeto

Projeto desenvolvido no **Profissão Cientista de Dados (EBAC)**, abrangendo os Módulos 39 e 40, com foco na aplicação e comparação de algoritmos de classificação para prever a propensão de compra de carros por clientes.

O **objetivo principal** é classificar se um cliente irá ou não adquirir um veículo com base em características demográficas e financeiras, comparando o desempenho de três abordagens: **XGBoost**, **SVM com kernel linear** e **SVM com kernel polinomial**.

---

## 🎯 Objetivos

* Carregar e verificar a base de dados (tipos, nulos, padronização)
* Realizar análise exploratória univariada e bivariada
* Aplicar Label Encoding na variável categórica `Gender`
* Analisar correlações entre variáveis e o target
* Separar a base em treino e teste
* Treinar o modelo XGBoost com ao menos 2 hiperparâmetros
* Realizar previsões e obter probabilidades por classe
* Avaliar o desempenho do XGBoost com acurácia, relatório de classificação e matriz de confusão
* Identificar as features mais importantes e comparar com a matriz de correlação
* Aplicar escalonamento com StandardScaler
* Treinar e avaliar SVM com kernel linear via GridSearchCV
* Treinar e avaliar SVM com kernel polinomial via GridSearchCV
* Comparar o desempenho dos três modelos

---

## 📁 Estrutura do Projeto

```
├── data/
│   └── CARRO_CLIENTES.csv
├── src/
│   ├── plot_utils.py
│   ├── data_utils.py
│   └── model_utils.py
├── MOD39_EXERCICIO.ipynb
├── MOD40_EXERCICIO.ipynb
└── README.md
```

---

## 🛠️ Tecnologias Utilizadas

* **Python 3.8+**
* **Pandas** - Manipulação e análise de dados
* **NumPy** - Operações numéricas
* **Matplotlib** - Visualização de dados
* **Seaborn** - Visualizações estatísticas
* **Scikit-learn** - Pré-processamento, divisão de dados, SVM, GridSearch e métricas de avaliação
* **XGBoost** - Modelagem preditiva com gradient boosting
* **Jupyter Notebook** - Ambiente de desenvolvimento

---

## 📊 Descrição dos Dados

O dataset contém informações de clientes com as seguintes variáveis:

| Variável | Descrição |
|----------|-----------|
| **User ID** | Identificador único do cliente (removida na análise) |
| **Gender** | Gênero do cliente |
| **Age** | Idade do cliente |
| **AnnualSalary** | Salário anual (em K$) |
| **Purchased** | Variável alvo — se o cliente comprou o carro (True/False) |

---

## 📈 Etapas Realizadas

### Pré-processamento (comum aos dois módulos)

- Carregamento do CSV com `pandas`
- Verificação de tipos de dados (`dtypes`)
- Conversão da coluna `Purchased` para tipo `bool`
- Verificação de dados nulos (`isnull().sum()`) e zeros
- Verificação de valores únicos em `Gender`
- Exclusão da coluna `User ID`
- Estatísticas descritivas com `describe()`
- Histogramas para `Age`, `Gender` e `AnnualSalary`
- Análise bivariada das variáveis em relação ao target `Purchased`
- **Label Encoding** aplicado à coluna `Gender`
- Mapa de correlação e correlação individual com o target

**Principais achados da análise de correlação:**
- `Age` apresentou a maior correlação com o target: **0,62**
- `AnnualSalary` apresentou correlação de **0,36** com o target
- As variáveis não demonstraram alta correlação entre si

---

### Módulo 39 — XGBoost

#### Separação dos dados

```python
X, Y = du.separar_x_y(base)
X_train, X_test, Y_train, Y_test = du.separar_treino_teste(X, Y)
```

#### Modelagem

```python
model_xgboost = xgb.XGBClassifier(
    max_depth=6,
    learning_rate=0.1,
    n_estimators=200,
    colsample_bytree=0.8
)
```

| Hiperparâmetro | Valor | Descrição |
|----------------|-------|-----------|
| `max_depth` | 6 | Profundidade máxima das árvores |
| `learning_rate` | 0.1 | Taxa de aprendizado por iteração |
| `n_estimators` | 200 | Número de árvores (iterações de boosting) |
| `colsample_bytree` | 0.8 | Percentual de features usadas por árvore |

#### Avaliação

- Previsões de classe com `predict()`
- Probabilidades por classe com `predict_proba()`
- Transformação das previsões para os rótulos originais com `inverse_transform()`
- Métricas: acurácia, relatório de classificação e matriz de confusão

#### Feature Importance

Importância extraída via `get_score(importance_type='gain')`.

As features mais importantes confirmaram a mesma ordem da matriz de correlação:

1. 🥇 **Age** — maior importância (gain ≈ 1.8)
2. 🥈 **AnnualSalary** — segunda feature mais relevante

---

### Módulo 40 — SVM

#### Escalonamento

O SVM é sensível à escala das features. Por isso, antes do treino foi aplicado o `StandardScaler`:

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

#### SVM com Kernel Linear

```python
svm_linear = SVC(kernel='linear')

param_grid = {'C': [0.01, 0.1, 1]}

grid_search = GridSearchCV(
    estimator=svm_linear,
    param_grid=param_grid,
    cv=3,
    scoring='accuracy',
    verbose=1
)

grid_search.fit(X_train_scaled, Y_train)
```

- Avaliação com melhor estimador via `best_estimator_`
- Métricas: melhor `C`, melhor score de validação e relatório de classificação

#### SVM com Kernel Polinomial

```python
svm_poly = SVC(kernel='poly')

param_grid = {'C': [0.01, 0.1, 1]}

grid_search_poly = GridSearchCV(
    estimator=svm_poly,
    param_grid=param_grid,
    cv=3,
    scoring='accuracy',
    verbose=1
)

grid_search_poly.fit(X_train_scaled, Y_train)
```

---

## ⚖️ Comparação dos Modelos

| Modelo | Observação |
|--------|------------|
| **XGBoost** | Melhor desempenho geral |
| **SVM kernel poly** | Melhor que o linear, embora com diferença pequena |
| **SVM kernel linear** | Menor desempenho entre os três |

O XGBoost superou ambos os modelos SVM nesta base, reforçando sua robustez para problemas de classificação binária com variáveis numéricas e categóricas codificadas.

---

## 🔍 Principais Insights

1. **Age** é a variável mais preditiva da propensão à compra, confirmado pela correlação (0,62) e pela feature importance do XGBoost
2. **AnnualSalary** é a segunda variável mais relevante
3. A EDA bem conduzida antecipou exatamente o que o modelo aprendeu
4. O escalonamento com `StandardScaler` é essencial para o SVM convergir corretamente
5. O kernel polinomial superou o linear no SVM, porém o XGBoost foi o algoritmo de melhor desempenho geral nesta base

---

## 👩‍💻 Autora

**Bruna S. R. Santos**

* 🔗 LinkedIn: [www.linkedin.com/in/brunasrsantos](https://www.linkedin.com/in/brunasrsantos)
* 📧 Email: brunasrsantos@gmail.com

---

## 📝 Licença

Este projeto está licenciado sob a **MIT License**.
