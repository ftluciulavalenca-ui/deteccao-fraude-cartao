# Detecção de Fraude em Cartão de Crédito com Desbalanceamento de Classes

* **Notebook:** `deteccao_fraude_cartao.ipynb`
* **Dataset:** [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Carregado localmente via `/content/creditcard.csv` no fluxo do Colab, não incluído no repositório por ultrapassar as limitações de tamanho do GitHub).

---

### 1. Problema e por que o desbalanceamento muda a avaliação
O dataset original é extremamente desbalanceado, contendo **284.807 transações** das quais apenas **492 são fraudes** (aproximadamente **0,172%** do total).

Em cenários de desbalanceamento severo como este, a métrica de **Acurácia é uma armadilha**. Se o modelo simplesmente classificar todas as transações como legítimas (classe 0), ele alcançará uma acurácia de **99,82%**, mas será completamente inútil para o negócio por não detectar nenhuma fraude. Por isso, as métricas corretas de avaliação são focadas estritamente na classe minoritária (Classe 1):
*   **Recall (Sensibilidade):** Mede a proporção de fraudes reais que o modelo conseguiu detectar. Um recall baixo significa que o banco está deixando fraudes passarem.
*   **Precisão:** Mede a proporção de alertas de fraude que eram realmente corretos. Uma precisão baixa gera um excesso de alarmes falsos, bloqueando cartões de clientes legítimos.
*   **F1-Score:** A média harmônica entre precisão e recall, fornecendo uma métrica única sobre a eficiência do modelo na classe minoritária.

---

### 2. Preparação dos dados
As etapas de preparação seguiram as melhores práticas de ciência de dados para evitar vazamento de dados (*data leakage*) e viabilizar o treinamento:
*   **Verificação de Nulos:** Verificamos com `df.isna().sum()` que não existem valores faltantes na base, eliminando a necessidade de qualquer remoção via `dropna()`.
*   **Divisão Treino/Teste Prévia:** Dividimos a base em 80% treino e 20% teste de forma estratificada (`stratify=y` com `random_state=42`), garantindo que o comportamento das fraudes permaneça proporcional nos dois conjuntos.
*   **Transformação Logarítmica:** Aplicamos a transformação logarítmica `np.log1p` na coluna `Amount` (Valor) para reduzir a forte assimetria característica do valor de compras.
*   **Padronização Isolada (Pipelines):** O `StandardScaler` foi ajustado apenas nas variáveis `Time` e `Amount` estritamente com os dados de treino dentro de um `ColumnTransformer` inserido em um `Pipeline`. Isso garantiu que os parâmetros de escala do conjunto de teste permanecessem invisíveis durante o treinamento.
*   **Tratamento do Desbalanceamento:** Empregamos o uso de parâmetros nativos de pesos de classe para penalizar erros na classe minoritária: `class_weight='balanced'` no Random Forest e `scale_pos_weight` calculado dinamicamente no XGBoost (proporção de negativos para positivos ~577.28).

---

### 3. Comparação entre modelos

Todas as métricas foram extraídas da avaliação direta do conjunto de teste:

| Modelo | Recall (fraude) | Precisão (fraude) | F1 (fraude) |
| :--- | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 0.6224 | 0.8243 | 0.7093 |
| **Random Forest (Balanced)** | 0.7449 | 0.9605 | 0.8391 |
| **XGBoost (Baseline)** | **0.8265** | 0.8710 | **0.8482** |
| **XGBoost (Otimizado via GridSearch)** | 0.7551 | 0.8043 | 0.7789 |

**Discussão do Trade-off e Escolha do Modelo:**
O modelo **XGBoost (Baseline)** foi selecionado como o campeão para este projeto. Ele apresentou o melhor equilíbrio geral (F1-Score de **0.8482**), conseguindo recuperar a maior parte das fraudes (**Recall de 82,65%**) com um nível muito baixo de falsos positivos (**Precisão de 87,10%**). 

O Random Forest é excelente caso o principal objetivo do negócio seja a prevenção extrema a perturbações de clientes bons (Precisão de **96,05%**), mas ele deixa passar 8% a mais de fraudes reais do que o XGBoost.

---

### 4. Limiar de decisão e explicação com SHAP

*   **Limiar de Decisão Escolhido:** Utilizamos a curva Precision-Recall calculada no conjunto de **treino** para buscar de forma automática o ponto em que o F1-score era maximizado. Para o XGBoost final, o limiar ótimo de decisão encontrado foi **0,8143**. Aplicar um limiar conservador como este prioriza a segurança contra alertas falsos, embora reduza ligeiramente o Recall no teste quando comparado ao limiar padrão de 0.5.
*   **Análise SHAP (Explicabilidade):**
    *   **Visão Global (Summary Plot):** Revelou que as variáveis latentes do PCA, principalmente `V17`, `V14`, `V12` e `V10`, são os principais impulsionadores da detecção de fraudes. Baixos valores numéricos nessas colunas estão diretamente associados a comportamentos fraudulentos.
    *   **Visão Local (Waterfall Plot):** Demonstrou, em uma transação fraudulenta real selecionada, como o desvio dessas variáveis empurra de forma drástica a probabilidade calculada pelo modelo para cima do limiar de segurança.

---

### 5. O que mudou em relação à abordagem da Expert
*   **Vazamento de dados eliminado:** Separamos os conjuntos de treino e teste **antes** de aplicar qualquer normalização, garantindo a integridade científica do modelo.
*   **Sem dropna desnecessário:** Removemos exclusões cegas da base ao confirmar através de código que a base original não possui nenhum registro nulo.
*   **Pipelines de Escalonamento Seletivo:** Restringimos a aplicação do `StandardScaler` apenas para as colunas `Time` e `Amount` dentro do pipeline, sem afetar de forma equivocada as variáveis que já passaram por redução de dimensionalidade PCA (`V1` a `V28`).
