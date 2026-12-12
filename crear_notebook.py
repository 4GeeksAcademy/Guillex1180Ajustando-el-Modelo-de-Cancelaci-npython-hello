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

# Título
cells.append(nbf.v4.new_markdown_cell(
    "# Predicción de Cancelación de Clientes (Churn)\n"
    "## Ajustando el Modelo de Cancelación\n\n"
    "En este notebook exploraremos, prepararemos datos y construiremos "
    "modelos de clasificación para predecir la cancelación de clientes."
))

# 1. Importación
cells.append(nbf.v4.new_markdown_cell(
    "## 1. Importación de Librerías\n\n"
    "Importamos las librerías necesarias para el análisis y modelado."
))

cells.append(nbf.v4.new_code_cell(
    "# Importación de librerías\n"
    "import pandas as pd\n"
    "import numpy as np\n"
    "import matplotlib.pyplot as plt\n"
    "import seaborn as sns\n"
    "\n"
    "from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV\n"
    "from sklearn.preprocessing import StandardScaler, LabelEncoder\n"
    "from sklearn.linear_model import LogisticRegression\n"
    "from sklearn.tree import DecisionTreeClassifier\n"
    "from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier\n"
    "from sklearn.metrics import (accuracy_score, precision_score, recall_score, \n"
    "                             f1_score, confusion_matrix, classification_report,\n"
    "                             roc_auc_score, roc_curve)\n"
    "\n"
    'sns.set_style("whitegrid")\n'
    'plt.rcParams["figure.figsize"] = (10, 6)\n'
    '\n'
    'print("Librerías importadas correctamente")'
))

# 2. Carga de datos
cells.append(nbf.v4.new_markdown_cell(
    "## 2. Carga de Datos\n\n"
    "Cargamos el dataset de cancelación de clientes. "
    "Si no existe un archivo local, generaremos datos sintéticos de ejemplo."
))

cells.append(nbf.v4.new_code_cell(
    "# Generar datos sintéticos de ejemplo\n"
    "np.random.seed(42)\n"
    "n_samples = 1000\n"
    "\n"
    "data = {\n"
    '    "antiguedad_meses": np.random.randint(1, 72, n_samples),\n'
    '    "gasto_mensual": np.random.uniform(10, 500, n_samples),\n'
    '    "numero_llamadas_soporte": np.random.randint(0, 20, n_samples),\n'
    '    "reclamos_abiertos": np.random.randint(0, 5, n_samples),\n'
    '    "tipo_contrato": np.random.choice(["basico", "premium", "empresarial"], n_samples),\n'
    '    "pago_automatico": np.random.choice([0, 1], n_samples),\n'
    '    "edad": np.random.randint(18, 80, n_samples),\n'
    '    "satisfaccion": np.random.randint(1, 6, n_samples)\n'
    "}\n"
    "\n"
    "df = pd.DataFrame(data)\n"
    "\n"
    "# Crear variable objetivo: cancelación (churn)\n"
    "prob_cancelacion = (\n"
    '    0.3 * (df["reclamos_abiertos"] > 2).astype(int) +\n'
    '    0.2 * (df["satisfaccion"] < 3).astype(int) +\n'
    '    0.2 * (df["numero_llamadas_soporte"] > 10).astype(int) +\n'
    '    0.1 * (df["tipo_contrato"] == "basico").astype(int) +\n'
    "    0.2 * np.random.random(n_samples)\n"
    ")\n"
    'df["cancelacion"] = (prob_cancelacion > 0.5).astype(int)\n'
    "\n"
    'print(f"Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")\n'
    'print(f"\\nProporción de cancelación:\\n{df[\'cancelacion\'].value_counts(normalize=True)}")\n'
    'print("\\nPrimeras filas:")\n'
    "df.head()"
))

# 3. EDA
cells.append(nbf.v4.new_markdown_cell(
    "## 3. Análisis Exploratorio de Datos (EDA)\n\n"
    "Visualizamos la distribución de las variables y la relación con la cancelación."
))

cells.append(nbf.v4.new_code_cell(
    '# Resumen estadístico\n'
    'print("Resumen estadístico del dataset:")\n'
    'df.describe(include="all")'
))

cells.append(nbf.v4.new_code_cell(
    '# Distribución de la variable objetivo\n'
    'fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n'
    '\n'
    'df["cancelacion"].value_counts().plot(kind="bar", ax=axes[0], color=["skyblue", "salmon"])\n'
    'axes[0].set_title("Distribución de Cancelación")\n'
    'axes[0].set_xlabel("Cancelación (0 = No, 1 = Sí)")\n'
    'axes[0].set_ylabel("Cantidad")\n'
    'axes[0].tick_params(axis="x", rotation=0)\n'
    '\n'
    'df["cancelacion"].value_counts().plot(kind="pie", ax=axes[1], autopct="%1.1f%%", \n'
    '                                       colors=["skyblue", "salmon"], startangle=90)\n'
    'axes[1].set_title("Proporción de Cancelación")\n'
    'axes[1].set_ylabel("")\n'
    '\n'
    'plt.tight_layout()\n'
    'plt.show()'
))

cells.append(nbf.v4.new_code_cell(
    '# Análisis de variables numéricas vs cancelación\n'
    'fig, axes = plt.subplots(2, 3, figsize=(16, 10))\n'
    'numericas = ["antiguedad_meses", "gasto_mensual", "numero_llamadas_soporte", \n'
    '             "reclamos_abiertos", "edad", "satisfaccion"]\n'
    '\n'
    'for ax, col in zip(axes.flatten(), numericas):\n'
    '    for clase in [0, 1]:\n'
    '        subset = df[df["cancelacion"] == clase]\n'
    '        ax.hist(subset[col], alpha=0.5, label="No cancela" if clase == 0 else "Cancela", bins=20)\n'
    '    ax.set_title(f"Distribución de {col}")\n'
    '    ax.set_xlabel(col)\n'
    '    ax.set_ylabel("Frecuencia")\n'
    '    ax.legend()\n'
    '\n'
    'plt.tight_layout()\n'
    'plt.show()'
))

cells.append(nbf.v4.new_code_cell(
    '# Matriz de correlación\n'
    'plt.figure(figsize=(12, 8))\n'
    'numeric_df = df.select_dtypes(include=[np.number])\n'
    'correlation = numeric_df.corr()\n'
    'sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)\n'
    'plt.title("Matriz de Correlación")\n'
    'plt.show()'
))

cells.append(nbf.v4.new_code_cell(
    '# Análisis de variables categóricas\n'
    'fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n'
    '\n'
    'pd.crosstab(df["tipo_contrato"], df["cancelacion"]).plot(kind="bar", ax=axes[0], \n'
    '                                                           color=["skyblue", "salmon"])\n'
    'axes[0].set_title("Cancelación por Tipo de Contrato")\n'
    'axes[0].set_xlabel("Tipo de Contrato")\n'
    'axes[0].set_ylabel("Cantidad")\n'
    'axes[0].legend(["No cancela", "Cancela"])\n'
    'axes[0].tick_params(axis="x", rotation=0)\n'
    '\n'
    'pd.crosstab(df["pago_automatico"], df["cancelacion"]).plot(kind="bar", ax=axes[1], \n'
    '                                                            color=["skyblue", "salmon"])\n'
    'axes[1].set_title("Cancelación por Pago Automático")\n'
    'axes[1].set_xlabel("Pago Automático (0 = No, 1 = Sí)")\n'
    'axes[1].set_ylabel("Cantidad")\n'
    'axes[1].legend(["No cancela", "Cancela"])\n'
    'axes[1].tick_params(axis="x", rotation=0)\n'
    '\n'
    'plt.tight_layout()\n'
    'plt.show()'
))

# 4. Preparación
cells.append(nbf.v4.new_markdown_cell(
    "## 4. Preparación de Datos\n\n"
    "Codificamos variables categóricas, separamos características y objetivo, "
    "y dividimos en train/test."
))

cells.append(nbf.v4.new_code_cell(
    '# Codificar variable categórica\n'
    'le = LabelEncoder()\n'
    'df["tipo_contrato_encoded"] = le.fit_transform(df["tipo_contrato"])\n'
    '\n'
    'feature_cols = ["antiguedad_meses", "gasto_mensual", "numero_llamadas_soporte", \n'
    '                "reclamos_abiertos", "tipo_contrato_encoded", "pago_automatico", \n'
    '                "edad", "satisfaccion"]\n'
    'X = df[feature_cols]\n'
    'y = df["cancelacion"]\n'
    '\n'
    'X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n'
    '\n'
    'scaler = StandardScaler()\n'
    'X_train_scaled = scaler.fit_transform(X_train)\n'
    'X_test_scaled = scaler.transform(X_test)\n'
    '\n'
    'print(f"Train: {X_train.shape[0]} muestras")\n'
    'print(f"Test: {X_test.shape[0]} muestras")\n'
    'print(f"Proporción de cancelación en train: {y_train.mean():.2%}")\n'
    'print(f"Proporción de cancelación en test: {y_test.mean():.2%}")'
))

# 5. Modelado
cells.append(nbf.v4.new_markdown_cell(
    "## 5. Modelado\n\n"
    "Entrenamos múltiples modelos de clasificación y comparamos su rendimiento."
))

cells.append(nbf.v4.new_code_cell(
    'modelos = {\n'
    '    "Regresión Logística": LogisticRegression(max_iter=1000, random_state=42),\n'
    '    "Árbol de Decisión": DecisionTreeClassifier(random_state=42),\n'
    '    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),\n'
    '    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42)\n'
    '}\n'
    '\n'
    'resultados = []\n'
    '\n'
    'for nombre, modelo in modelos.items():\n'
    '    modelo.fit(X_train_scaled, y_train)\n'
    '    y_pred = modelo.predict(X_test_scaled)\n'
    '    y_pred_proba = modelo.predict_proba(X_test_scaled)[:, 1]\n'
    '    \n'
    '    resultados.append({\n'
    '        "Modelo": nombre,\n'
    '        "Accuracy": accuracy_score(y_test, y_pred),\n'
    '        "Precision": precision_score(y_test, y_pred),\n'
    '        "Recall": recall_score(y_test, y_pred),\n'
    '        "F1-Score": f1_score(y_test, y_pred),\n'
    '        "ROC-AUC": roc_auc_score(y_test, y_pred_proba)\n'
    '    })\n'
    '    \n'
    '    print(f"\\n{"="*50}")\n'
    '    print(f"Modelo: {nombre}")\n'
    '    print(f"{"="*50}")\n'
    '    print(classification_report(y_test, y_pred, target_names=["No Cancela", "Cancela"]))\n'
    '\n'
    'df_resultados = pd.DataFrame(resultados).sort_values("F1-Score", ascending=False)\n'
    'print("\\n\\nComparación de Modelos:")\n'
    'print("="*60)\n'
    'df_resultados'
))

cells.append(nbf.v4.new_code_cell(
    '# Visualización de la comparación\n'
    'fig, axes = plt.subplots(1, 2, figsize=(16, 6))\n'
    '\n'
    'metricas = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]\n'
    'x = np.arange(len(metricas))\n'
    'width = 0.2\n'
    '\n'
    'for i, (_, row) in enumerate(df_resultados.iterrows()):\n'
    '    valores = [row[m] for m in metricas]\n'
    '    axes[0].bar(x + i*width, valores, width, label=row["Modelo"])\n'
    '\n'
    'axes[0].set_title("Comparación de Métricas por Modelo")\n'
    'axes[0].set_xlabel("Métrica")\n'
    'axes[0].set_ylabel("Puntuación")\n'
    'axes[0].set_xticks(x + width * 1.5)\n'
    'axes[0].set_xticklabels(metricas, rotation=45)\n'
    'axes[0].legend()\n'
    'axes[0].set_ylim(0, 1)\n'
    'axes[0].grid(axis="y", alpha=0.3)\n'
    '\n'
    'axes[1].barh(df_resultados["Modelo"], df_resultados["F1-Score"], color="steelblue", alpha=0.7, label="F1-Score")\n'
    'axes[1].barh(df_resultados["Modelo"], df_resultados["ROC-AUC"], color="coral", alpha=0.5, label="ROC-AUC")\n'
    'axes[1].set_title("F1-Score vs ROC-AUC por Modelo")\n'
    'axes[1].set_xlabel("Puntuación")\n'
    'axes[1].legend()\n'
    'axes[1].grid(axis="x", alpha=0.3)\n'
    '\n'
    'plt.tight_layout()\n'
    'plt.show()'
))

cells.append(nbf.v4.new_code_cell(
    '# Curva ROC\n'
    'plt.figure(figsize=(10, 8))\n'
    '\n'
    'for nombre, modelo in modelos.items():\n'
    '    y_pred_proba = modelo.predict_proba(X_test_scaled)[:, 1]\n'
    '    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)\n'
    '    auc = roc_auc_score(y_test, y_pred_proba)\n'
    '    plt.plot(fpr, tpr, lw=2, label=f"{nombre} (AUC = {auc:.3f})")\n'
    '\n'
    'plt.plot([0, 1], [0, 1], "k--", lw=2, label="Clasificador Aleatorio")\n'
    'plt.xlim([0.0, 1.0])\n'
    'plt.ylim([0.0, 1.05])\n'
    'plt.xlabel("Tasa de Falsos Positivos (FPR)")\n'
    'plt.ylabel("Tasa de Verdaderos Positivos (TPR)")\n'
    'plt.title("Curvas ROC - Comparación de Modelos")\n'
    'plt.legend(loc="lower right")\n'
    'plt.grid(alpha=0.3)\n'
    'plt.show()'
))

# 6. Matriz de confusión
cells.append(nbf.v4.new_markdown_cell(
    "## 6. Mejor Modelo: Matriz de Confusión\n\n"
    "Veamos la matriz de confusión del mejor modelo (Random Forest)."
))

cells.append(nbf.v4.new_code_cell(
    'mejor_modelo = RandomForestClassifier(n_estimators=100, random_state=42)\n'
    'mejor_modelo.fit(X_train_scaled, y_train)\n'
    'y_pred_mejor = mejor_modelo.predict(X_test_scaled)\n'
    '\n'
    'cm = confusion_matrix(y_test, y_pred_mejor)\n'
    '\n'
    'plt.figure(figsize=(8, 6))\n'
    'sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", \n'
    '            xticklabels=["No Cancela", "Cancela"], \n'
    '            yticklabels=["No Cancela", "Cancela"])\n'
    'plt.title("Matriz de Confusión - Random Forest")\n'
    'plt.xlabel("Predicción")\n'
    'plt.ylabel("Real")\n'
    'plt.show()\n'
    '\n'
    'print(classification_report(y_test, y_pred_mejor, target_names=["No Cancela", "Cancela"]))'
))

# 7. Importancia
cells.append(nbf.v4.new_markdown_cell(
    "## 7. Importancia de Características\n\n"
    "Analizamos qué variables son más importantes para predecir la cancelación."
))

cells.append(nbf.v4.new_code_cell(
    'importancias = mejor_modelo.feature_importances_\n'
    'indices = np.argsort(importancias)[::-1]\n'
    '\n'
    'plt.figure(figsize=(10, 6))\n'
    'plt.barh(range(len(indices)), importancias[indices], color="steelblue")\n'
    'plt.yticks(range(len(indices)), [feature_cols[i] for i in indices])\n'
    'plt.xlabel("Importancia")\n'
    'plt.title("Importancia de Características - Random Forest")\n'
    'plt.gca().invert_yaxis()\n'
    'plt.tight_layout()\n'
    'plt.show()\n'
    '\n'
    'print("\\nRanking de características:")\n'
    'for i, idx in enumerate(indices):\n'
    '    print(f"{i+1}. {feature_cols[idx]}: {importancias[idx]:.3f}")'
))

# 8. Conclusiones
cells.append(nbf.v4.new_markdown_cell(
    "## 8. Conclusiones\n\nResumen de los hallazgos del análisis."
))

cells.append(nbf.v4.new_code_cell(
    'mejor_fila = df_resultados.iloc[0]\n'
    'print("RESULTADOS FINALES")\n'
    'print("="*60)\n'
    "print(f\"Mejor modelo: {mejor_fila['Modelo']}\")\n"
    "print(f\"Accuracy:  {mejor_fila['Accuracy']:.2%}\")\n"
    "print(f\"Precision: {mejor_fila['Precision']:.2%}\")\n"
    "print(f\"Recall:    {mejor_fila['Recall']:.2%}\")\n"
    "print(f\"F1-Score:  {mejor_fila['F1-Score']:.2%}\")\n"
    "print(f\"ROC-AUC:   {mejor_fila['ROC-AUC']:.2%}\")\n"
    'print("="*60)\n'
    'print("\\nLas características más importantes para predecir cancelación son:")\n'
    'for i, idx in enumerate(indices[:5]):\n'
    '    print(f"  {i+1}. {feature_cols[idx]}")'
))

nb.cells = cells
nbf.write(nb, 'notebook.ipynb')
print("Notebook creado exitosamente")
