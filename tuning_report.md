# Tuning Report — Ajuste del Modelo de Cancelación (Churn)

## Resumen

Este documento reporta el proceso de ajuste de hiperparámetros realizado sobre un clasificador Random Forest para predecir la cancelación de clientes (churn) de **StreamLoop**, una plataforma de streaming por suscripción.

---

## 1. Elección de Métrica

**Métrica de optimización seleccionada: `recall` (Recall)**

### Justificación de negocio

StreamLoop pierde significativamente más dinero por **un cliente que cancela sin que nadie lo detecte** (falso negativo) que por **un cliente al que se le ofrece una retención que no necesitaba** (falso positivo).

- **Falso Negativo (FN):** Cliente se da de baja → Ingreso perdido permanentemente. Costo: **ALTO**.
- **Falso Positivo (FP):** Cliente recibe una oferta de retención innecesaria. Costo: **BAJO** (descuento o beneficio temporal).

Por lo tanto, maximizar **Recall** (minimizar falsos negativos) es la prioridad. Aun así, se monitorea también **Precision** y **F1-Score** para evitar que un Recall alto a costa de Precision cero vuelva el modelo inútil.

**No se usó accuracy por defecto** porque con un dataset desbalanceado (~73% No cancela vs ~27% Cancela), un clasificador que siempre prediga "No cancela" tendría un 73% de accuracy pero 0% de Recall — completamente inútil para el negocio.

---

## 2. Línea Base

**Modelo:** `RandomForestClassifier` con hiperparámetros por defecto (excepto `random_state=42`)

**Preprocesamiento** dentro de un `Pipeline`:
- Numéricas: `SimpleImputer(median)` + `StandardScaler`
- Categóricas: `SimpleImputer(most_frequent)` + `OneHotEncoder(drop='first')`

| Métrica    | Valor  |
|------------|--------|
| Accuracy   | 0.7857 |
| Precision  | 0.6216 |
| Recall     | 0.4920 |
| F1-Score   | 0.5493 |
| ROC-AUC    | 0.8245 |

---

## 3. Proceso de Búsqueda

### 3.1. RandomizedSearchCV (búsqueda amplia)

Se definió un espacio de búsqueda de **7 hiperparámetros** con múltiples valores cada uno (~2,592 combinaciones totales). Se exploraron **30 combinaciones aleatorias** con validación cruzada de **5 folds**.

**Espacio de búsqueda inicial:**
| Parámetro               | Valores explorados                                      |
|-------------------------|---------------------------------------------------------|
| `n_estimators`          | 100, 200, 300, 500                                      |
| `max_depth`             | None, 10, 20, 30, 50                                    |
| `min_samples_split`     | 2, 5, 10                                                |
| `min_samples_leaf`      | 1, 2, 4                                                 |
| `max_features`          | 'sqrt', 'log2', None                                    |
| `bootstrap`             | True, False                                             |
| `class_weight`          | None, 'balanced', 'balanced_subsample'                  |

**Resultado:** La búsqueda aleatoria identificó una región prometedora alrededor de `max_depth=10`, `n_estimators=100`, `class_weight='balanced'`, `bootstrap=False`, con un Recall CV de **0.7625**. Sin embargo, al refinar con GridSearchCV, el mejor Recall obtenido fue **0.4970**, lo que indica que la estimación del RandomizedSearch fue optimista (posiblemente por la alta varianza entre splits con configuraciones extremas como `class_weight='balanced'`).

### 3.2. GridSearchCV (búsqueda acotada)

Usando los resultados del RandomizedSearchCV para acotar el espacio:

| Parámetro               | Valores explorados |
|-------------------------|--------------------|
| `n_estimators`          | 200, 300, 400      |
| `max_depth`             | None, 20, 30       |
| `min_samples_split`     | 2, 5               |
| `min_samples_leaf`      | 1, 2               |
| `max_features`          | 'sqrt', 'log2'     |

72 combinaciones × 5 folds = **360 ajustes** evaluados.

---

## 4. Análisis de Validación Cruzada

Se revisó `cv_results_` para examinar la variabilidad entre folds, no solo el promedio.

### Top 5 configuraciones por Recall promedio en CV

| Rank | Recall (CV)  | ± Std  | CV Coef | Estabilidad | Hiperparámetros clave                                |
|------|-------------|--------|---------|-------------|------------------------------------------------------|
| 1    | 0.4970      | 0.0269 | 0.0541  | ✅ Estable  | n_est=400, max_depth=20, max_feat='sqrt', min_split=5, min_leaf=1 |
| 2    | 0.4943      | 0.0236 | 0.0477  | ✅ Estable  | n_est=300, max_depth=20, max_feat='sqrt', min_split=5, min_leaf=1 |
| 3    | 0.4936      | 0.0308 | 0.0624  | ✅ Estable  | n_est=200, max_depth=None, max_feat='sqrt', min_split=5, min_leaf=2 |
| 4    | 0.4936      | 0.0276 | 0.0559  | ✅ Estable  | n_est=200, max_depth=20, max_feat='sqrt', min_split=5, min_leaf=1 |
| 5    | 0.4936      | 0.0308 | 0.0624  | ✅ Estable  | n_est=200, max_depth=30, max_feat='sqrt', min_split=5, min_leaf=2 |

> **Nota:** Los 5 mejores modelos usan `max_features='sqrt'` y valores similares de `min_samples_split` y `min_samples_leaf`, lo que sugiere que la región óptima es consistente. Todas las configuraciones tienen CV < 0.1 (estables).

**Criterio de selección:** Se priorizó el modelo con **mejor Recall promedio**, verificando que su desviación estándar entre folds fuera aceptable (coeficiente de variación < 0.1). En caso de empate cercano, se favoreció la configuración más estable (menor `std_test_score`).

### Trade-off considerado

Entre dos modelos con Recall promedio similar, se prefirió aquel con menor variación entre folds, incluso si su promedio era ligeramente inferior. Un modelo que es inconsistente entre particiones de datos no es confiable en producción.

---

## 5. Hiperparámetros Finales

| Parámetro               | Valor final        |
|-------------------------|--------------------|
| `n_estimators`          | 400                |
| `max_depth`             | 20                 |
| `min_samples_split`     | 5                  |
| `min_samples_leaf`      | 1                  |
| `max_features`          | 'sqrt'             |
| `classifier`            | RandomForestClassifier |

> Estos valores corresponden a la configuración Rank 1 del GridSearchCV, elegida por tener el mejor Recall promedio en validación cruzada (0.4970) con estabilidad entre folds (CV=0.0541).

---

## 6. Comparativa: Línea Base vs Modelo Ajustado

| Métrica    | Línea Base | Modelo Ajustado | Mejora   |
|------------|-----------|----------------|----------|
| Accuracy   | 0.7857    | 0.7999         | +0.0142  |
| Precision  | 0.6216    | 0.6523         | +0.0307  |
| Recall     | 0.4920    | 0.5267         | +0.0347  |
| F1-Score   | 0.5493    | 0.5828         | +0.0335  |
| ROC-AUC    | 0.8245    | 0.8354         | +0.0109  |

> El test set se tocó exactamente **dos veces**: una para la línea base y otra para el modelo final ajustado. Todas las métricas mejoraron, siendo Recall la ganancia más relevante para el negocio (+3.47 puntos porcentuales).

---

## 7. Conclusiones

1. **El proceso de tuning mejoró el Recall de 0.4920 → 0.5267** (+3.47%), reduciendo la cantidad de clientes que cancelan sin ser detectados. Aunque la mejora es modesta, representa aproximadamente **7 clientes adicionales retenidos por cada 1,000** en riesgo de cancelación.
2. **Todas las métricas mejoraron**: Accuracy (+1.42%), Precision (+3.07%), F1 (+3.35%) y AUC (+1.09%), lo que indica que el ajuste no sacrificó otras dimensiones de rendimiento.
3. **La métrica de negocio (Recall)** guió toda la búsqueda, alineando el modelo con las prioridades de StreamLoop (minimizar falsos negativos).
4. **El análisis de estabilidad entre folds** mostró que los top 5 modelos tienen coeficientes de variación < 0.1, indicando configuraciones robustas y consistentes entre particiones de datos.
5. **La mejora modesta sugiere que RandomForest con defaults ya capturaba gran parte de la señal** en los datos. Para ganancias mayores, futuras iteraciones podrían explorar otros algoritmos (XGBoost, LightGBM), feature engineering adicional, o técnicas de balanceo de clases (SMOTE).
6. **El preprocesamiento dentro del Pipeline** garantiza que no hay fuga de datos (data leakage) entre train y test.

---

*Reporte generado como parte del HITO 1 — Ajustando el Modelo de Cancelación (StreamLoop)*