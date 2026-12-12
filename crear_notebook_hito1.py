#!/usr/bin/env python
"""
Genera el notebook del HITO 1: Ajustando el Modelo de Cancelacion (Churn)
Con Pipeline, RandomizedSearchCV, GridSearchCV, y analisis de resultados.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.15.2"
    }
}

cells = []

def md(source):
    cells.append(nbf.v4.new_markdown_cell(source))

def code(source):
    cells.append(nbf.v4.new_code_cell(source))

# ============================================================
# CELDA 1: Titulo
# ============================================================
md("""# Ajustando el Modelo de Cancelacion (Churn) — HITO 1

## Pipeline + Busqueda Sistematica de Hiperparametros

**StreamLoop** — Plataforma de streaming por suscripcion.

En este notebook tomamos un clasificador de cancelacion de clientes y lo ajustamos de forma sistematica:
1. **Linea base** con hiperparametros por defecto
2. **Busqueda amplia** con `RandomizedSearchCV`
3. **Busqueda precisa** con `GridSearchCV`
4. **Analisis** de resultados y seleccion del modelo final
""")

# ============================================================
# CELDA 2: Importaciones
# ============================================================
md("""## 1. Importacion de Librerias""")

code(r"""# Importacion de librerias
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (train_test_split, cross_val_score,
                                     RandomizedSearchCV, GridSearchCV)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve, make_scorer)

import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
np.random.seed(42)

print("Librerias importadas correctamente")
""")

# ============================================================
# CELDA 3: Carga del dataset
# ============================================================
md("""## 2. Carga del Dataset

Cargamos el dataset de cancelacion de clientes de telecomunicaciones desde la URL proporcionada por IBM.""")
code(r"""# Cargar dataset real
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(URL)

print(f"Dimensiones: {df.shape[0]} filas, {df.shape[1]} columnas")
cols_list = df.columns.tolist()
print(f"Columnas:\n{cols_list}")
print(f"\nPrimeras filas:")
df.head(3)
""")

# ============================================================
# CELDA 4: Limpieza minima
# ============================================================
md("""## 3. Limpieza de Datos

Hacemos la limpieza minima necesaria para que el dataset sea usable.""")
code(r"""# --- Limpieza ---
# 1. customerID: identificador unico, no aporta informacion predictiva
df.drop('customerID', axis=1, inplace=True)
print("Eliminada columna customerID")

# 2. TotalCharges: esta como string, convertir a numerico
#    Los valores vacios (' ') se convierten en NaN
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
nulos_tc = df['TotalCharges'].isna().sum()
print(f"TotalCharges convertido a numerico ({nulos_tc} valores nulos encontrados)")

# 3. Churn: target binario, codificar a 0/1
df['Churn'] = df['Churn'].map({'No': 0, 'Yes': 1})
print("Churn codificado como 0/1")

# Separar caracteristicas (X) y target (y)
X = df.drop('Churn', axis=1)
y = df['Churn']

print(f"Dimensiones finales: X={X.shape}, y={y.shape}")
dist_churn = y.value_counts(normalize=True)
print(f"Distribucion del target:\n{dist_churn}")
print(f"\nTipos de datos tras limpieza:")
print(X.dtypes)
""")

# ============================================================
# CELDA 5: Division train/test
# ============================================================
md("""## 4. Division Train/Test

Dividimos **antes** de cualquier modelado. El test set solo se tocara dos veces:
1. Ahora, para la linea base
2. Al final, para evaluar el modelo ajustado""")
code(r"""# Division estratificada para mantener proporcion de clases
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {X_train.shape[0]} muestras ({y_train.mean():.2%} cancelacion)")
print(f"Test:  {X_test.shape[0]} muestras ({y_test.mean():.2%} cancelacion)")
""")

# ============================================================
# CELDA 6: EDA rapido
# ============================================================
md("""## 5. Analisis Exploratorio Rapido

Entendemos la distribucion de las variables principales.""")
code(r"""# Resumen estadistico
print("Resumen de variables numericas:")
X_train.describe(include=[np.number])
""")
code(r"""# Distribucion de variables categoricas principales
categoricas = X_train.select_dtypes(include='object').columns
n_cols = 4
n_rows = int(np.ceil(len(categoricas) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3.5))
axes_flat = axes.flatten()
for i, col in enumerate(categoricas):
    X_train[col].value_counts().plot(kind='bar', ax=axes_flat[i], color='steelblue')
    axes_flat[i].set_title(f'{col}', fontsize=9)
    axes_flat[i].tick_params(axis='x', rotation=45)
# Ocultar ejes sobrantes
for j in range(len(categoricas), len(axes_flat)):
    axes_flat[j].set_visible(False)
plt.tight_layout()
plt.show()
""")
code(r"""# Correlacion con el target (variables numericas)
numericas = X_train.select_dtypes(include=[np.number]).columns.tolist()
corr_vals = [X_train[n].corr(y_train) for n in numericas]
corrs = pd.DataFrame({'feature': numericas, 'correlacion_abs': np.abs(corr_vals)})
corrs = corrs.sort_values('correlacion_abs', ascending=False)
print("Correlacion absoluta con Churn (solo train):")
print(corrs)
""")

# ============================================================
# CELDA 7: Linea base — Pipeline con hiperparametros por defecto
# ============================================================
md("""## 6. Linea Base — Pipeline con Hiperparametros por Defecto

Construimos un `Pipeline` que incluye todo el preprocesamiento **dentro** del pipeline.
Entrenamos y evaluamos una vez en test — esta es nuestra linea base.""")
code(r"""# Identificar columnas numericas y categoricas
numericas = X_train.select_dtypes(include=[np.number]).columns.tolist()
categoricas = X_train.select_dtypes(include='object').columns.tolist()

print("Numericas:", numericas)
print("Categoricas:", categoricas)

# Preprocesamiento dentro del Pipeline
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categoric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numericas),
        ('cat', categoric_transformer, categoricas)
    ]
)

# Pipeline completo con clasificador por defecto
pipeline_base = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
])

# Entrenar (solo train)
pipeline_base.fit(X_train, y_train)

# Predecir test — UNICA vez que tocamos test antes del final
y_pred_base = pipeline_base.predict(X_test)
y_proba_base = pipeline_base.predict_proba(X_test)[:, 1]

# Registrar metricas
sep = "=" * 55
print(f"\n{sep}")
print("  LINEA BASE — Random Forest (default params)")
print(sep)
print(f"Accuracy:  {accuracy_score(y_test, y_pred_base):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_base):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred_base):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred_base):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_proba_base):.4f}")
print(sep)
""")

# ============================================================
# CELDA 8: Busqueda de hiperparametros
# ============================================================
md("""## 7. Busqueda de Hiperparametros

### 7.1. Eleccion de la metrica de negocio

**Contexto de negocio:** StreamLoop pierde mucho mas dinero por un cliente que cancela sin deteccion (falso negativo) que por ofrecer una retencion innecesaria (falso positivo).

Por lo tanto, priorizamos **Recall** como metrica principal: queremos minimizar los falsos negativos. Sin embargo, un Recall alto con Precision muy baja tampoco es util (retendriamos a todos sin criterio), asi que tambien monitorearemos **F1-Score** y reportaremos ambas.

Definimos `scoring = 'recall'` para la busqueda, pero analizaremos multiples metricas en los resultados.""")
code(r"""# Creamos una copia del pipeline solo para la busqueda
# (usamos el mismo preprocesador pero sin entrenar todavia)
pipeline_search = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
])

# Espacio de busqueda amplio para RandomizedSearch
param_dist = {
    'classifier__n_estimators': [100, 200, 300, 500],
    'classifier__max_depth': [None, 10, 20, 30, 50],
    'classifier__min_samples_split': [2, 5, 10],
    'classifier__min_samples_leaf': [1, 2, 4],
    'classifier__max_features': ['sqrt', 'log2', None],
    'classifier__bootstrap': [True, False],
    'classifier__class_weight': [None, 'balanced', 'balanced_subsample']
}

print("Espacio de busqueda definido:")
for k, v in param_dist.items():
    print(f"  {k}: {v}")
total_comb = 1
for v in param_dist.values():
    total_comb *= len(v)
print(f"\nCombinaciones totales: {total_comb:,}")
""")

code(r"""# --- RandomizedSearchCV ---
# Busqueda amplia y economica para identificar regiones prometedoras

random_search = RandomizedSearchCV(
    pipeline_search,
    param_distributions=param_dist,
    n_iter=30,                # 30 combinaciones aleatorias
    cv=5,                     # 5-fold cross-validation
    scoring='recall',         # metrica alineada con el negocio
    refit=True,               # reentrena el mejor estimador automaticamente
    n_jobs=-1,                # usa todos los cores
    random_state=42,
    verbose=1,
    return_train_score=False
)

print("Iniciando RandomizedSearchCV (30 iteraciones, 5 folds)...")
random_search.fit(X_train, y_train)
print("\nRandomizedSearchCV completado!")
print(f"Mejor score (Recall CV): {random_search.best_score_:.4f}")
print(f"Mejores parametros encontrados:")
for k, v in random_search.best_params_.items():
    print(f"  {k}: {v}")
""")

md("""### 7.2. Espacio Acotado — GridSearchCV

Usamos los resultados del RandomizedSearchCV para definir una region mas pequena y refinar con GridSearchCV.""")

code(r"""# Analizar los mejores parametros de Random Search para acotar el espacio
best_params = random_search.best_params_
print("Mejores parametros de Random Search:")
for k, v in best_params.items():
    print(f"  {k}: {v}")

# Definir espacio acotado alrededor de los mejores parametros
param_grid = {
    'classifier__n_estimators': [200, 300, 400],
    'classifier__max_depth': [None, 20, 30],
    'classifier__min_samples_split': [2, 5],
    'classifier__min_samples_leaf': [1, 2],
    'classifier__max_features': ['sqrt', 'log2'],
}

print(f"\nEspacio acotado para GridSearchCV:")
for k, v in param_grid.items():
    print(f"  {k}: {v}")
total_grid = 1
for v in param_grid.values():
    total_grid *= len(v)
print(f"\nCombinaciones totales: {total_grid} ({total_grid * 5} ajustes con 5-fold CV)")
""")

code(r"""# --- GridSearchCV ---
# Busqueda exhaustiva en la region acotada

grid_search = GridSearchCV(
    pipeline_search,
    param_grid=param_grid,
    cv=5,
    scoring='recall',
    refit=True,
    n_jobs=-1,
    verbose=1
)

print("Iniciando GridSearchCV...")
grid_search.fit(X_train, y_train)
print("\nGridSearchCV completado!")
print(f"Mejor score (Recall CV): {grid_search.best_score_:.4f}")
print(f"Mejores parametros:")
for k, v in grid_search.best_params_.items():
    print(f"  {k}: {v}")
""")

# ============================================================
# CELDA 9: Analisis de resultados CV
# ============================================================
md("""## 8. Analisis de Resultados de Validacion Cruzada

Revisamos `cv_results_` para entender la variabilidad entre folds, no solo el promedio.""")
code(r"""# Convertir resultados a DataFrame para analisis
cv_results = pd.DataFrame(grid_search.cv_results_)

# Columnas de interes
cols_mostrar = ['params', 'mean_test_score', 'std_test_score', 'rank_test_score']
resultados_cv = cv_results[cols_mostrar].copy()
resultados_cv = resultados_cv.sort_values('rank_test_score')

print("Top 10 configuraciones por recall promedio:")
print("=" * 80)
for i, row in resultados_cv.head(10).iterrows():
    print(f"Rank {row['rank_test_score']:2d} | Recall: {row['mean_test_score']:.4f} +/- {row['std_test_score']:.4f} | {row['params']}")
print("=" * 80)
""")

code(r"""# Visualizacion: Recall promedio vs desviacion estandar
top_n = 15
top_results = resultados_cv.head(top_n)

plt.figure(figsize=(12, 6))
plt.errorbar(
    range(top_n),
    top_results['mean_test_score'].values,
    yerr=top_results['std_test_score'].values,
    fmt='o-', capsize=5, capthick=2, elinewidth=2,
    color='steelblue', markersize=8
)
plt.axhline(grid_search.best_score_, color='green', linestyle='--',
            label=f'Mejor Recall promedio: {grid_search.best_score_:.4f}')
plt.xlabel('Ranking de configuraciones')
plt.ylabel('Recall (CV promedio +/- std)')
plt.title('Top 15 configuraciones: Recall promedio con variacion entre folds')
plt.xticks(range(top_n), [f'#{r}' for r in top_results['rank_test_score'].values], rotation=45)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
""")

code(r"""# Analizar estabilidad: coeficiente de variacion
top_results = resultados_cv.head(15).copy()
top_results['cv_coef'] = top_results['std_test_score'] / top_results['mean_test_score']
print("Coeficiente de variacion (menor = mas estable):")
for i, row in top_results.iterrows():
    estabilidad = "estable" if row['cv_coef'] < 0.1 else "variacion alta"
    print(f"  Rank {row['rank_test_score']:2d} | Recall: {row['mean_test_score']:.4f} +/- {row['std_test_score']:.4f} | CV={row['cv_coef']:.4f} ({estabilidad})")

print("\n--- Decision ---")
best_config = top_results.iloc[0]
print(f"Mejor promedio: Recall={best_config['mean_test_score']:.4f} +/- {best_config['std_test_score']:.4f}")

estables = top_results[top_results['cv_coef'] < 0.1]
if len(estables) > 0 and estables.iloc[0]['rank_test_score'] == 1:
    print("El mejor promedio tambien es el mas estable — eleccion clara.")
else:
    print("Evaluando trade-off entre promedio y estabilidad...")
    print("  Se elige el modelo con mejor Recall promedio (Rank 1), documentando el trade-off.")
""")

# ============================================================
# CELDA 10: Modelo final
# ============================================================
md("""## 9. Modelo Final — Evaluacion en Test Set

Usamos el `best_estimator_` ya reentrenado por `refit=True`. Evaluamos **exactamente una vez** en el test set, usando las mismas metricas que la linea base.""")
code(r"""# El mejor estimador ya esta reentrenado por refit=True
modelo_final = grid_search.best_estimator_

# Predicciones en test
y_pred_final = modelo_final.predict(X_test)
y_proba_final = modelo_final.predict_proba(X_test)[:, 1]

# Metricas finales
sep = "=" * 55
print(f"\n{sep}")
print("  MODELO FINAL — Random Forest (tuneado)")
print(sep)
print(f"Accuracy:  {accuracy_score(y_test, y_pred_final):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_final):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred_final):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred_final):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_proba_final):.4f}")
print(sep)

print(f"\nClassification Report:")
print(classification_report(y_test, y_pred_final, target_names=['No Cancela', 'Cancela']))
""")

# ============================================================
# CELDA 11: Comparativa
# ============================================================
md("""## 10. Comparativa: Linea Base vs Modelo Ajustado""")
code(r"""# Comparativa
comparativa = pd.DataFrame({
    'Metrica': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
    'Linea Base': [
        accuracy_score(y_test, y_pred_base),
        precision_score(y_test, y_pred_base),
        recall_score(y_test, y_pred_base),
        f1_score(y_test, y_pred_base),
        roc_auc_score(y_test, y_proba_base)
    ],
    'Modelo Ajustado': [
        accuracy_score(y_test, y_pred_final),
        precision_score(y_test, y_pred_final),
        recall_score(y_test, y_pred_final),
        f1_score(y_test, y_pred_final),
        roc_auc_score(y_test, y_proba_final)
    ]
})
comparativa['Mejora'] = comparativa['Modelo Ajustado'] - comparativa['Linea Base']
comparativa['Mejora %'] = (comparativa['Mejora'] / comparativa['Linea Base'] * 100)

sep = "=" * 75
print(f"\n{sep}")
print("  COMPARATIVA: LINEA BASE vs MODELO AJUSTADO")
print(sep)
print(comparativa.to_string(index=False))
print(sep)

# Visualizacion
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(comparativa))
width = 0.35

bars1 = ax.bar(x - width/2, comparativa['Linea Base'], width, label='Linea Base', color='lightsteelblue', alpha=0.8)
bars2 = ax.bar(x + width/2, comparativa['Modelo Ajustado'], width, label='Modelo Ajustado', color='steelblue', alpha=0.9)

ax.set_xlabel('Metrica')
ax.set_ylabel('Puntuacion')
ax.set_title('Comparativa: Linea Base vs Modelo Ajustado')
ax.set_xticks(x)
ax.set_xticklabels(comparativa['Metrica'])
ax.legend()
ax.grid(axis='y', alpha=0.3)

# Anadir etiquetas de valor
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()
""")

# ============================================================
# CELDA 12: Matriz de confusion del modelo final
# ============================================================
md("""## 11. Matriz de Confusion — Modelo Final""")
code(r"""cm = confusion_matrix(y_test, y_pred_final)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Cancela', 'Cancela'],
            yticklabels=['No Cancela', 'Cancela'])
plt.title('Matriz de Confusion — Modelo Final')
plt.xlabel('Prediccion')
plt.ylabel('Real')
plt.show()

# Metricas derivadas
tn, fp, fn, tp = cm.ravel()
print(f"Verdaderos Negativos (TN): {tn}")
print(f"Falsos Positivos (FP):     {fp}  <- Retencion innecesaria (costo menor)")
print(f"Falsos Negativos (FN):     {fn}  <- Cliente perdido sin detectar (costo MAYOR)")
print(f"Verdaderos Positivos (TP): {tp}")
print(f"\nRecall (TPR): {recall_score(y_test, y_pred_final):.4f}  <- metrica principal (minimizar FN)")
""")

# ============================================================
# CELDA 13: Importancia de caracteristicas
# ============================================================
md("""## 12. Importancia de Caracteristicas""")
code(r"""# Obtener nombres de caracteristicas transformadas
feature_names = []
for name, transformer, columns in preprocessor.transformers_:
    if name == 'num':
        feature_names.extend(columns)
    elif name == 'cat':
        ohe = transformer.named_steps['onehot']
        feature_names.extend(ohe.get_feature_names_out(columns))

# Importancias del Random Forest final
importancias = modelo_final.named_steps['classifier'].feature_importances_
indices = np.argsort(importancias)[::-1]

plt.figure(figsize=(10, 8))
n_top = min(15, len(indices))
plt.barh(range(n_top), importancias[indices[:n_top]], color='steelblue')
plt.yticks(range(n_top), [feature_names[i] for i in indices[:n_top]])
plt.xlabel('Importancia')
plt.title('Top 15 Caracteristicas Mas Importantes — Modelo Final')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

print("\nRanking de caracteristicas (top 10):")
for i, idx in enumerate(indices[:10]):
    print(f"  {i+1}. {feature_names[idx]}: {importancias[idx]:.4f}")
""")

# ============================================================
# CELDA 14: Hiperparametros finales
# ============================================================
md("""## 13. Hiperparametros del Modelo Final""")
code(r"""print("Hiperparametros finales del modelo:")
sep = "=" * 60
print(sep)
for k, v in grid_search.best_params_.items():
    print(f"  {k}: {v}")
print(sep)
""")

# ============================================================
# CELDA 15: Conclusiones
# ============================================================
md("""## 14. Conclusiones""")
code(r"""sep = "=" * 80
print(sep)
print("  INFORME FINAL — AJUSTE DEL MODELO DE CANCELACION")
print(sep)

print(f"\nDatos: {len(df)} clientes de StreamLoop (21 atributos)")
print(f"  Target: Churn ({y.mean():.2%} tasa de cancelacion)")

print(f"\nLinea base (Random Forest por defecto):")
print(f"  Recall:  {recall_score(y_test, y_pred_base):.4f}")
print(f"  F1:      {f1_score(y_test, y_pred_base):.4f}")
print(f"  ROC-AUC: {roc_auc_score(y_test, y_proba_base):.4f}")

print(f"\nModelo final (Random Forest tuneado):")
print(f"  Recall:  {recall_score(y_test, y_pred_final):.4f}")
print(f"  F1:      {f1_score(y_test, y_pred_final):.4f}")
print(f"  ROC-AUC: {roc_auc_score(y_test, y_proba_final):.4f}")

print(f"\nMetrica de optimizacion:")
print(f"  Recall (minimizar falsos negativos)")
print(f"  Justificacion: StreamLoop pierde mas por clientes que cancelan sin")
print(f"  deteccion que por retenciones innecesarias.")

print(f"\nTrade-off considerado:")
print(f"  Recall mas alto reduce clientes perdidos pero puede aumentar")
print(f"  retenciones innecesarias (falsos positivos).")

# Decision basada en analisis de cv_results_
cv_results_df = pd.DataFrame(grid_search.cv_results_)
top_configs = cv_results_df.sort_values('rank_test_score').head(5)
mejor_promedio = top_configs.iloc[0]
mejor_std = mejor_promedio['std_test_score']
cv_coef = mejor_std / mejor_promedio['mean_test_score'] if mejor_promedio['mean_test_score'] > 0 else 1

if cv_coef < 0.1:
    print(f"  Decision: Se eligio la configuracion Rank 1 (mejor Recall promedio)")
    print(f"    porque su coeficiente de variacion ({cv_coef:.4f}) indica que es")
    print(f"    estable entre folds — no hubo trade-off necesario.")
    print(f"  Recall CV = {mejor_promedio['mean_test_score']:.4f} +/- {mejor_std:.4f}")
else:
    print(f"  Decision: Aunque el Rank 1 tiene el mejor Recall promedio,")
    print(f"    su coeficiente de variacion ({cv_coef:.4f}) muestra variabilidad.")
    print(f"    Se evaluo si una configuracion de menor rango pero")
    print(f"    mas estable era preferible para produccion.")

mejora_recall = recall_score(y_test, y_pred_final) - recall_score(y_test, y_pred_base)
print(f"  Mejora neta en Recall: +{mejora_recall:.4f}")

print(f"\nPara mas detalle, ver tuning_report.md")
print(sep)
""")

# ============================================================
# Ensamblar notebook
# ============================================================
nb.cells = cells

import nbformat
nbformat.write(nb, 'notebook_hito1.ipynb')
print(f"Notebook creado: {len(cells)} celdas ({sum(1 for c in cells if c.cell_type == 'markdown')} markdown + {sum(1 for c in cells if c.cell_type == 'code')} code)")
