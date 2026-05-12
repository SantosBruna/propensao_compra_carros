# 📊 Projeto: Propensão à Compra de Carros com XGBoost

## 📌 Sobre o Projeto

Projeto desenvolvido no **Profissão Cientista de Dados — Módulo 39**, focado na aplicação do algoritmo **XGBoost** para prever a propensão de compra de carros por clientes.

O **objetivo principal** é classificar se um cliente irá ou não adquirir um veículo com base em características demográficas e financeiras, utilizando o modelo XGBoost com ajuste de hiperparâmetros.

---

## 🎯 Objetivos

* Carregar e verificar a base de dados (tipos, nulos, padronização)
* Realizar análise exploratória univariada e bivariada
* Aplicar Label Encoding na variável categórica `Gender`
* Analisar correlações entre variáveis e o target
* Separar a base em treino e teste
* Treinar o modelo XGBoost com ao menos 2 hiperparâmetros
* Realizar previsões e obter probabilidades por classe
* Avaliar o desempenho do modelo com acurácia, relatório de classificação e matriz de confusão
* Identificar as features mais importantes e comparar com a matriz de correlação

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
└── README.md
```

---

## 🛠️ Tecnologias Utilizadas

* **Python 3.8+**
* **Pandas** - Manipulação e análise de dados
* **NumPy** - Operações numéricas
* **Matplotlib** - Visualização de dados
* **Seaborn** - Visualizações estatísticas
* **Scikit-learn** - Pré-processamento, divisão de dados e métricas de avaliação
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

### 1. Carregamento e Verificação da Base

- Carregamento do CSV com `pandas`
- Verificação de tipos de dados (`dtypes`)
- Conversão da coluna `Purchased` para tipo `bool`
- Verificação de dados nulos (`isnull().sum()`) e zeros
- Verificação de valores únicos em `Gender`
- Exclusão da coluna `User ID` (não utilizada na modelagem)

### 2. Análise Exploratória

- Estatísticas descritivas com `describe()`
- Histogramas para `Age`, `Gender` e `AnnualSalary`
- Análise bivariada das variáveis em relação ao target `Purchased`

### 3. Pré-processamento

- **Label Encoding** aplicado à coluna `Gender`

### 4. Análise de Correlação

- Mapa de correlação com heatmap
- Correlação individual de cada variável numérica com o target

**Principais achados:**
- `Age` apresentou a maior correlação com o target: **0,62**
- `AnnualSalary` apresentou correlação de **0,36** com o target
- As variáveis não demonstraram alta correlação entre si

### 5. Separação Treino/Teste

```python
X, Y = du.separar_x_y(base)
X_train, X_test, Y_train, Y_test = du.separar_treino_teste(X, Y)
```

### 6. Modelagem com XGBoost

Hiperparâmetros utilizados:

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

### 7. Avaliação do Modelo

- Previsões de classe com `predict()`
- Probabilidades por classe com `predict_proba()`
- Transformação das previsões para os rótulos originais com `inverse_transform()`
- Métricas: **acurácia**, **relatório de classificação** (precisão, recall, F1) e **matriz de confusão**

### 8. Feature Importance

Importância extraída via `get_score(importance_type='gain')`.

**Resultado:** as features mais importantes foram as mesmas identificadas na matriz de correlação e na mesma ordem:

1. 🥇 **Age** — maior importância (gain ≈ 1.8)
2. 🥈 **AnnualSalary** — segunda feature mais relevante

---

## 🔍 Principais Insights

1. **Age** é a variável mais preditiva da propensão à compra, confirmado tanto pela correlação (0,62) quanto pela feature importance do XGBoost
2. **AnnualSalary** é a segunda variável mais relevante para a classificação
3. A análise de correlação e a feature importance do XGBoost convergiram para as mesmas conclusões, reforçando a consistência dos resultados

---

## 👩‍💻 Autora

**Bruna S. R. Santos**

* 🔗 LinkedIn: [www.linkedin.com/in/brunasrsantos](https://www.linkedin.com/in/brunasrsantos)
* 📧 Email: brunasrsantos@gmail.com

---

## 📝 Licença

Este projeto está licenciado sob a **MIT License**.
