# Detecção de Fraude em Cartão de Crédito

Projeto de Machine Learning aplicado à detecção de fraudes em transações de cartão de crédito em um cenário de forte desbalanceamento de classes, cobrindo preparação de dados, treinamento e comparação de modelos, ajuste de limiar e interpretabilidade com SHAP.

## 1. O Problema e o Impacto do Desbalanceamento na Avaliação
Em bases reais de transações financeiras, a classe legítima (`0`) representa a ampla maioria dos eventos, enquanto as fraudes (`1`) são raras (no conjunto de teste avaliado, há **56.864** transações legítimas contra **98** fraudes).

Nesse contexto, a **acurácia** se torna enganosa: um modelo que classifique quase tudo como não fraude atinge acurácia próxima de `1.00`, mas falha em capturar o risco real. Por isso, a avaliação foca na **classe minoritária (fraude = 1)** por meio de:
- **Precisão (Precision):** proporção de alertas de fraude que realmente são fraudes (evita bloqueios indevidos e atrito com o cliente).
- **Recall (Revocação):** proporção de fraudes reais que o modelo consegue capturar (reduz perdas financeiras diretas).
- **F1-Score:** média harmônica entre precisão e recall, equilibrando os dois tipos de erro.

## 2. Preparação dos Dados
Nesta etapa, estruturamos o pipeline de tratamento de dados para mitigar riscos de vazamento e garantir consistência teórica na modelagem:

Isolamento das Variáveis: Separamos a variável dependente (alvo) Class das variáveis preditoras explicativas do dataset.
Divisão Estratificada: Dividimos o dataset em conjuntos de treino (80%) e teste (20%) de maneira estratificada (stratify=y), garantindo que a baixíssima proporção de casos de fraudes fosse preservada idêntica em ambos os conjuntos.
Tratamento de Assimetria: Aplicamos a transformação logarítmica (np.log1p) na coluna Amount nos subconjuntos criados para suavizar a distribuição de valores de transações financeiras e reduzir o impacto de outliers no desempenho dos modelos.
Pré-processamento Isolado (Escalonamento): Configuramos um ColumnTransformer que padroniza (StandardScaler) apenas as variáveis numéricas originais (Time e Amount), preservando as colunas V1 a V28 (que já haviam sido transformadas por PCA) intactas. Esse pré-processador é executado exclusivamente dentro de nossos Pipelines de modelagem para evitar qualquer tipo de data leakage.
## 3. Comparação entre os Modelos (Classe 1 — Fraude)
Métricas obtidas no conjunto de teste:

| Modelo | Precisão (Classe 1) | Recall (Classe 1) | F1-Score (Classe 1) |
| :--- | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.8243 | 0.6224 | 0.7093 |
| Random Forest (Balanced) | 0.9605 | 0.7449 | 0.8391 |
| XGBoost (Baseline) | 0.8710 | 0.8265 | 0.8482 |
| XGBoost (Otimizado + Limiar Ajustado) | 0.8043 | 0.7551 | 0.7789 |

## 4. Limiar de Decisão e Análise com SHAP
Limiar escolhido: 0.8143, calibrado estritamente no conjunto de treino a partir da curva Precision-Recall buscando maximizar o F1-score (y_prob >= 0.8143). No teste, o modelo otimizado obteve uma precisão de 0.8043 (80,43%), recall de 0.7551 (75,51%) e F1-score de 0.7789 (77,89%) para a detecção de fraude (Classe 1).
O que o SHAP mostrou: com o TreeExplainer aplicado sobre uma amostra de 2.000 registros do conjunto de teste transformado, o summary plot evidenciou que as variáveis V14, V3, V11, V19 e V9 estão entre as de maior impacto global nas previsões do XGBoost. Especificamente, valores muito baixos das variáveis de segurança geradas pelo PCA (como V14 e V12) exercem uma força de empurrão acentuada que eleva o score de risco do modelo. O gráfico waterfall detalha de forma exata a soma dessas contribuições locais a partir do valor base (base value) para calcular a probabilidade final individual das transações de fraudes reais encontradas na amostra (como nos índices identificados [1109, 1299, 1383]).

## 5. O Que Eu Mudei em Relação à Expert
1. Prevenção de Vazamento de Dados (Data Leakage)

O que foi implementado:
A separação entre os conjuntos de treinamento e teste foi realizada de forma estratificada e antes de qualquer etapa de transformação, escalonamento ou cálculo estatístico. Além disso, foram criadas cópias explícitas dos dados antes da aplicação de transformações não lineares, como o uso de log1p na variável Amount.

Por que isso é importante:
Qualquer cálculo realizado sobre o conjunto completo de dados antes da divisão pode introduzir informações do conjunto de teste no treinamento do modelo. Esse fenômeno, conhecido como data leakage, gera métricas artificialmente elevadas e não representa o comportamento real do modelo em ambiente de produção. Ao isolar corretamente os dados desde o início do processo, garantimos uma avaliação mais confiável e realista.

2. Estruturação do Pré-processamento com Pipeline e ColumnTransformer

O que foi implementado:
O fluxo de pré-processamento foi reorganizado utilizando os recursos Pipeline e ColumnTransformer da biblioteca scikit-learn. Dessa forma, todas as transformações necessárias passaram a ser executadas de maneira padronizada e integrada ao processo de treinamento do modelo.

Por que isso é importante:
Essa abordagem elimina inconsistências entre os conjuntos de treino e teste, reduz a possibilidade de erros relacionados ao alinhamento das variáveis e garante que as mesmas transformações sejam aplicadas em todas as etapas do processo. Além disso, a integração do pré-processamento com modelos como o XGBoost evita problemas comuns, como incompatibilidades de atributos (feature_names mismatch) e falhas de dimensionalidade.

3. Ajuste Adequado do Limiar de Decisão (Threshold Tuning)

O que foi implementado:
A definição do limiar de classificação foi realizada exclusivamente com base nos dados do conjunto de treinamento. Após a identificação do valor mais adequado, esse limiar foi mantido fixo e aplicado posteriormente ao conjunto de teste.

Por que isso é importante:
Utilizar o conjunto de teste para calibrar o limiar de decisão compromete a imparcialidade da avaliação, pois significa utilizar informações do resultado final para otimizar o modelo. Ao restringir esse ajuste ao conjunto de treinamento, preservamos a independência do teste e garantimos uma validação mais justa e representativa do desempenho real.

4. Otimização Integrada de Hiperparâmetros com GridSearchCV

O que foi implementado:
A busca pelos melhores hiperparâmetros foi conduzida por meio do GridSearchCV, avaliando o pipeline completo de processamento e modelagem. Como objetivo principal, foi utilizada a métrica Recall, priorizando a identificação do maior número possível de transações fraudulentas.

Por que isso é importante:
Ao executar a validação cruzada dentro do próprio pipeline, todas as etapas de transformação e treinamento são repetidas corretamente em cada fold de validação. Isso reduz o risco de vazamento de informações durante a busca de hiperparâmetros e proporciona uma estimativa mais robusta e confiável do desempenho do modelo. Além disso, a escolha do Recall como métrica principal está alinhada ao objetivo de negócio de minimizar a ocorrência de fraudes não detectadas.
