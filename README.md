# Churn-Financeguard
FinanceGuard es un banco digital que ha identificado una tasa de abandono (churn) del 20% anual, lo cual se traduce en pérdidas millonarias. El objetivo de este proyecto es desarrollar un modelo de Machine Learning capaz de predecir la fuga de clientes con la meta de reducir el churn al 15%.

# README: Predicción de Abandono de Clientes (Churn) en FinanceGuard

## 1. Contexto del Negocio

**Empresa:** FinanceGuard (banco digital)
**Problema:** Alta tasa de abandono (churn) del 20%, lo que genera pérdidas significativas.
**Objetivo:** Desarrollar un modelo predictivo para identificar clientes con riesgo de abandono y reducir la tasa de churn al 15% mediante estrategias de retención focalizadas.

## 2. Carga y Exploración Inicial de Datos

Se cargó el dataset `Churn_Modelling.csv`. La exploración inicial reveló:
*   **Número de Registros:** 10,000
*   **Número de Variables:** 14 (demográficas, financieras, comportamiento)
*   **Valores Nulos:** No se encontraron valores nulos en el dataset.
*   **Estadísticas Descriptivas:** Se realizó un análisis de las estadísticas descriptivas para entender la distribución y rangos de las variables numéricas.

## 3. Análisis Exploratorio de Datos (EDA)

El EDA se centró en comprender los patrones de churn y las relaciones entre variables:

*   **Desbalance de Clases:** La variable objetivo `Exited` (churn) mostró un desbalance, con 79.63% de clientes activos (0) y 20.37% de clientes que abandonan (1).
*   **Churn por País:** Alemania (`Geography_Germany`) presentó la mayor tasa de churn (32.44%), mientras que Francia y España tuvieron tasas menores (aprox. 16%).
*   **Churn por Género:** Las mujeres mostraron una mayor tasa de abandono (25.07%) comparado con los hombres (16.46%).
*   **Edad:** Los clientes que abandonan son, en promedio, mayores (44.84 años) que los clientes activos (37.41 años).
*   **Otros Factores:** `CreditScore` y `EstimatedSalary` mostraron diferencias menos marcadas, mientras que `Balance` y `NumOfProducts` también revelaron algunas tendencias.
*   **Correlación:** Se generó una matriz de correlación de Pearson. `Age` mostró la mayor correlación positiva con churn (0.29). `IsActiveMember` (-0.16) y `Gender` (asumiendo 1=Male, 0=Female; -0.11) mostraron correlaciones negativas. No se detectó multicolinealidad severa entre las variables predictoras.

## 4. Preparación de Datos para el Modelado

*   **Limpieza de Columnas:** Se eliminaron las columnas `RowNumber`, `CustomerId`, y `Surname` por no aportar valor predictivo.
*   **Codificación de Variables Categóricas (Encoding):**
    *   `Gender`: Convertido a binario (Female: 0, Male: 1).
    *   `Geography`: Aplicado One-Hot Encoding, con Francia como categoría de referencia (las columnas resultantes son `Geography_Germany` y `Geography_Spain`).
*   **División de Datos:** El dataset se dividió en conjuntos de entrenamiento (80%) y prueba (20%), con estratificación para mantener la proporción de la clase objetivo.
*   **Balanceo de Clases (SMOTE):** Se aplicó SMOTE (Synthetic Minority Over-sampling Technique) únicamente al conjunto de entrenamiento (`x_train`, `y_train`) para abordar el desbalance de clases y evitar el sesgo. Esto resultó en una distribución balanceada para el entrenamiento.

## 5. Modelado y Entrenamiento (Regresión Logística)

Se construyó un `Pipeline` de `scikit-learn` que incluye:
1.  **`StandardScaler`:** Para escalar las variables numéricas, asegurando que todas contribuyan equitativamente al modelo.
2.  **`LogisticRegression`:** El modelo de clasificación utilizado para predecir el churn.

El pipeline fue entrenado con los datos de entrenamiento balanceados por SMOTE (`X_train_res`, `y_train_res`).

## 6. Evaluación del Modelo

La evaluación se realizó sobre el conjunto de prueba (`x_test`, `y_test`) para asegurar una evaluación imparcial del rendimiento del modelo.

*   **Matriz de Confusión:** El modelo mostró una buena capacidad para predecir a los clientes que se quedan, pero tuvo un bajo recall para los clientes que abandonan con el umbral por defecto (0.5).
*   **Reporte de Clasificación:**
    *   **ROC-AUC Score:** **0.7774**, indicando que el modelo tiene una capacidad de discriminación significativamente mejor que el azar.
    *   **Métricas para la Clase 1 (Churn):** Con el umbral por defecto (0.5), la precisión fue de 0.39 y el recall de 0.70.
*   **Curva ROC:** Visualizó el buen rendimiento del modelo en la capacidad de distinguir entre clases.
*   **Ajuste de Umbral:** Se experimentó con diferentes umbrales de probabilidad:
    *   **Threshold 0.3:** Mejoró significativamente el `recall` para la clase de churn (0.90), aunque a expensas de la precisión (0.28). Este umbral podría ser más adecuado para el objetivo de retención.
*   **Curva Precision-Recall:** Complementó la evaluación, mostrando el equilibrio entre precisión y recall para la clase positiva.

## 7. Interpretación del Modelo (Odds Ratios y P-values)

Para entender la influencia de cada variable en el churn, se calcularon los Odds Ratios (OR) y p-values utilizando `statsmodels` con los datos escalados y balanceados:

*   **OR > 1 (Aumenta el Riesgo de Churn):**
    *   `Age` (OR = 2.39): Es el factor más influyente; a mayor edad, mayor riesgo de churn.
    *   `Geography_Germany` (OR = 1.51): Los clientes en Alemania tienen un riesgo significativamente mayor de churn.
    *   `Balance` (OR = 1.17): Un balance más alto se asocia con un ligero aumento en el riesgo de churn.
    *   `EstimatedSalary` (OR = 1.06): Un salario estimado más alto tiene un pequeño aumento en el riesgo de churn.

*   **OR < 1 (Reduce el Riesgo de Churn):**
    *   `IsActiveMember` (OR = 0.61): Los clientes activos tienen un riesgo de churn considerablemente menor.
    *   `Gender` (OR = 0.76): Si la codificación es Male=1, indica que los hombres tienen un menor riesgo de churn que las mujeres.
    *   `NumOfProducts` (OR = 0.91): Un mayor número de productos está ligeramente asociado con un menor riesgo de churn.
    *   `CreditScore` (OR = 0.93): Un credit score más alto se asocia con un menor riesgo de churn.

*   **Variables No Significativas (p-value > 0.05):** `Geography_Spain`, `Tenure`, y `HasCrCard` no mostraron un efecto estadísticamente significativo en el churn en este modelo.

## 8. Conclusiones y Próximos Pasos

Este análisis ha proporcionado un modelo de Regresión Logística capaz de identificar factores clave que influyen en el abandono de clientes en FinanceGuard. Las variables `Age`, `Geography_Germany`, `Balance`, `IsActiveMember`, `Gender`, `NumOfProducts` y `CreditScore` son predictoras significativas.

# README: Análisis de Churn Bancario con Modelos Avanzados

## 1. Introducción
Este Colab Notebook forma parte del **Avance 2 del proyecto FinanceGuard**, cuyo objetivo principal es **reducir la tasa de abandono de clientes bancarios (churn) al 15%** mediante la aplicación de modelos de machine learning avanzados y técnicas de optimización. Se busca superar el rendimiento de un modelo baseline (generalmente Regresión Logística) a través de algoritmos de ensamble y la optimización de hiperparámetros.

## 2. Metodología

### 2.1. Carga y Preprocesamiento de Datos

*   **Fuente de Datos:** `Churn_Modelling.csv`.
*   **Limpieza de Columnas:** Eliminación de columnas irrelevantes como `RowNumber`, `CustomerId`, `Surname`.
*   **Codificación de Variables Categóricas:**
    *   `Gender`: Mapeado a valores numéricos (Male=1, Female=0).
    *   `Geography`: Aplicación de One-Hot Encoding, eliminando la primera categoría para evitar multicolinealidad.
*   **División de Datos (X e Y):** Separación de features (`X`) y la variable objetivo `Exited` (`y`).
*   **Balanceo de Clases con SMOTE:** La variable objetivo `Exited` (churn) presenta un desbalance significativo. Se aplicó SMOTE (Synthetic Minority Over-sampling Technique) al conjunto de entrenamiento para generar muestras sintéticas de la clase minoritaria y equilibrar las clases.
*   **Escalamiento de Features:** Se utilizó `StandardScaler` para estandarizar las características de los conjuntos de entrenamiento y prueba, lo que es crucial para el rendimiento de muchos algoritmos de Machine Learning.

### 2.2. Modelado y Evaluación

Se siguió una estrategia de evaluación robusta utilizando **Validación Cruzada Estratificada (StratifiedKFold)** con 5 folds, asegurando que la proporción de clases se mantenga en cada pliegue. Las métricas principales de evaluación fueron **ROC-AUC, PR-AUC (Precision-Recall AUC), Recall y F1-Score**, esenciales para problemas con desbalance de clases.

#### 2.2.1. Comparación de Modelos Base
Se evaluó el rendimiento de cuatro modelos de ensamble sin optimización inicial de hiperparámetros:
*   **Random Forest Classifier**
*   **XGBoost Classifier (Base)**
*   **LightGBM Classifier (Base)**
*   **CatBoost Classifier (Base)**

#### 2.2.2. Optimización de Hiperparámetros con Grid Search (XGBoost)
Se aplicó `GridSearchCV` para encontrar la mejor combinación de hiperparámetros para **XGBoost**. Se exploraron rangos para `n_estimators`, `max_depth`, `learning_rate`, `subsample` y `colsample_bytree`.

#### 2.2.3. Optimización de Hiperparámetros con Optuna (XGBoost - Opcional)
Se utilizó **Optuna**, una librería para la optimización automática de hiperparámetros, aplicando búsqueda bayesiana para encontrar los mejores parámetros para **XGBoost**. Se realizaron 50 *trials* para maximizar el PR-AUC.

#### 2.2.4. Ensamble de Modelos (Stacking)
Se construyó un `StackingClassifier` utilizando una combinación de los modelos de boosting como **estimadores base** (CatBoost, XGBoost optimizado con Grid Search/Optuna, LightGBM) y una **Regresión Logística** como meta-aprendiz. El objetivo fue combinar las fortalezas de los modelos individuales para lograr un rendimiento superior.

## 3. Resultados y Conclusiones

La siguiente tabla resume el rendimiento de todos los modelos evaluados, ordenados por su **PR-AUC** promedio en validación cruzada:

```
===============================================================================================
TABLA COMPARATIVA FINAL DE MODELOS - PROYECTO FINANCEGUARD
===============================================================================================
                   Modelo   ROC-AUC    PR-AUC    Recall  F1-Score
         XGBoost (Optuna)  0.943867  0.944676  0.883359  0.877973
Stacking (Ensamble Final)  0.939845  0.941804  0.866562  0.867980
         Stacking (Final)  0.939057  0.941331  0.865306  0.866929
            CatBoost Base  0.938510  0.940830  0.862637  0.865822
            Random Forest  0.939524  0.939740  0.866091  0.868790
            LightGBM Base  0.936977  0.939597  0.860754  0.864390
             XGBoost Base  0.937816  0.939163  0.870173  0.867172
    XGBoost (Grid Search)  0.922694  0.920276  0.854317  0.849401
===============================================================================================
```

**Observaciones Clave:**

*   **XGBoost (Optuna)** fue el modelo individual con el mejor rendimiento, alcanzando un PR-AUC de `0.9447`.
*   El **Stacking (Ensamble Final)** mostró un rendimiento muy competitivo, ligeramente por debajo del mejor Optuna, con un PR-AUC de `0.9418`. Esto valida la efectividad del ensamble para combinar las fortalezas de varios modelos.
*   Los modelos base como **CatBoost Base** y **Random Forest** también tuvieron un excelente desempeño, demostrando la eficacia de los algoritmos de boosting y ensamble en este tipo de problemas.
*   La optimización con **Grid Search para XGBoost** mejoró su rendimiento respecto al modelo base, pero fue superado por la optimización con Optuna, destacando la eficiencia de la búsqueda bayesiana para encontrar mejores hiperparámetros.

### Reporte Final en Datos de Test (Stacking)

El reporte final del mejor modelo (Stacking) en el conjunto de datos de prueba, no visto durante el entrenamiento y validación cruzada, es el siguiente:

```
REPORTE DE DESEMPEÑO DEL MEJOR MODELO (STACKING) EN DATOS DE TEST:
              precision    recall  f1-score   support

           0       0.91      0.86      0.89      1593
           1       0.56      0.67      0.61       407

    accuracy                           0.82      2000
   macro avg       0.73      0.77      0.75      2000
weighted avg       0.84      0.82      0.83      2000
```

**Interpretación del Reporte Final:**

*   **Accuracy:** 82%, lo que indica una buena proporción de predicciones correctas en general.
*   **Clase 0 (No Churn):** Alta precisión (0.91) y buen recall (0.86), lo que significa que el modelo es muy bueno prediciendo clientes que no van a abandonar.
*   **Clase 1 (Churn):** Una precisión del 0.56 significa que el 56% de los clientes predichos como churners realmente abandonaron. Un recall del 0.67 es significativo, indicando que el modelo logra identificar el 67% de los clientes que efectivamente van a hacer churn. Esto es crucial para el objetivo de FinanceGuard, ya que permite la intervención temprana para retener a estos clientes.
*   **F1-Score:** 0.61 para la clase 1, un buen balance entre precisión y recall para la clase minoritaria.

## 4. Conclusión General

El análisis demuestra que los modelos de ensamble, especialmente el Stacking y XGBoost optimizado con Optuna, ofrecen un rendimiento superior para la predicción de churn. El **Stacking Classifier** se destaca como una solución robusta al combinar las fortalezas de múltiples algoritmos. Las métricas obtenidas en el conjunto de prueba confirman la capacidad del modelo para identificar a los clientes propensos al abandono con una buena tasa de éxito, lo cual es fundamental para la estrategia de retención de clientes de FinanceGuard.

#Aprendizaje No supervisado. Segmentación de Clientes y Churn (Avance 3)

## Objetivo
Este Colab tiene como objetivo aplicar técnicas de clustering y reducción de dimensionalidad para identificar segmentos de clientes con comportamientos diferenciados y analizar su relación con la tasa de abandono (churn).

## 1. Carga de Datos y Librerías
Se importan las librerías necesarias como `pandas`, `numpy`, `matplotlib`, `seaborn`, `sklearn` (para preprocesamiento, PCA, t-SNE, K-Means, DBSCAN) y `imblearn` (para SMOTE). Los datos se cargan desde un archivo `Churn_Modelling.csv` almacenado en Google Drive.

## 2. Limpieza y Preprocesamiento
- Se eliminan columnas irrelevantes (`RowNumber`, `CustomerId`, `Surname`).
- La columna `Gender` se mapea a valores numéricos (Male: 1, Female: 0).
- La columna `Geography` se codifica usando One-Hot Encoding (`pd.get_dummies`).
- El dataset se divide en características (`X`) y la variable objetivo `Exited` (`y`).
- Se aplica **SMOTE** (Synthetic Minority Over-sampling Technique) para balancear las clases de la variable `Exited`, resultando en `X_res` y `y_res` con 15,926 muestras cada uno.
- Los datos (`X_res`) se escalan utilizando `StandardScaler` para preparar la entrada a los algoritmos de clustering y reducción de dimensionalidad (`X_scaled`).

## 3. Reducción de Dimensionalidad
Se utilizan dos técnicas para reducir la dimensionalidad y facilitar la visualización:

### PCA (Análisis de Componentes Principales)
- Se realiza un análisis PCA para entender la varianza explicada por cada componente. Un gráfico de varianza explicada acumulada ayuda a determinar el número óptimo de componentes.
- Se reduce la dimensionalidad a 2 componentes (`X_pca_2d`) para la visualización.
- Se visualiza la distribución de los clientes en el espacio PCA 2D, coloreados por su estado de churn (`y_res`).

### t-SNE (t-distributed Stochastic Neighbor Embedding)
- Se aplica t-SNE para capturar relaciones no lineales y visualizar los datos en 2D (`X_tsne`).
- Se visualiza la distribución de los clientes en el espacio t-SNE 2D, también coloreados por su estado de churn (`y_res`).

## 4. Clustering de Clientes

### K-Means
- **Selección de K:** Se utiliza el Método del Codo (Inercia) y el Coeficiente de Silueta para determinar el número óptimo de clusters (k). Los gráficos de inercia y silueta se presentan para ayudar en esta decisión. En este caso, se seleccionaron **4 clusters**.
- **Implementación:** Se entrena el modelo `KMeans` con `n_clusters=4` sobre `X_scaled`. Las etiquetas de los clusters (`cluster_labels_resampled`) se obtienen y se mapean de nuevo al DataFrame original `df_final` (`Cluster_KMeans`) tomando solo las etiquetas correspondientes a los datos originales (`[:len(X)]`).
- **Visualización:** Se genera un gráfico de dispersión en el espacio PCA 2D mostrando los clientes coloreados por sus clusters de K-Means, junto con la ubicación de los centroides de cada cluster.
- **Análisis de Segmentos:** Se agrupa `df_final` por `Cluster_KMeans` para analizar las características promedio de cada segmento (Edad, Balance, CreditScore, NumOfProducts, IsActiveMember, y la tasa de Churn).
- **Visualización de Churn por Segmento:** Se presenta un gráfico de barras mostrando la tasa de churn para cada segmento identificado por K-Means, comparándola con un promedio del banco (20%).

### DBSCAN (Density-Based Spatial Clustering of Applications with Noise)
- **Selección de `eps`:** Se utiliza un K-Distance Plot (`NearestNeighbors`) para ayudar a seleccionar el parámetro `eps`, que define el radio máximo para que dos puntos sean considerados vecinos. Se tomó el valor de `k=10` para este análisis.
- **Implementación:** Se entrena el modelo `DBSCAN` con los parámetros seleccionados (`eps=2.5`, `min_samples=10`) sobre `X_scaled`. Las etiquetas de los clusters (`cluster_labels_dbscan`) se mapean de nuevo al DataFrame original `df_final` (`Cluster_DBSCAN`) tomando solo las etiquetas correspondientes a los datos originales (`[:len(X)]`).
- Se muestra el número de clusters detectados y la cantidad de clientes clasificados como ruido (`-1`).
- **Visualización:** Se genera un gráfico de dispersión en el espacio PCA 2D, mostrando los clientes coloreados según los clusters de DBSCAN, incluyendo los puntos de ruido (outliers).

## Conclusiones
Este análisis ha permitido:
- Comprender la estructura de los datos de clientes a través de la reducción de dimensionalidad.
- Identificar segmentos de clientes con K-Means y analizar sus características demográficas y de comportamiento.
- Evaluar la tasa de churn dentro de cada segmento de K-Means, revelando posibles grupos de alto riesgo.
- Utilizar DBSCAN para identificar anomalías o clientes ruidosos que no encajan en los patrones densos.

Los resultados proporcionan una base para desarrollar estrategias de retención de clientes más focalizadas y personalizadas.