import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# ==========================================
# 1. FUNCIONES DE DISTANCIA
# ==========================================
def distancia_euclidiana(x1, x2):
    return np.sqrt(np.sum((x1 - x2)**2))

def distancia_manhattan(x1, x2):
    return np.sum(np.abs(x1 - x2))

def distancia_chebyshev(x1, x2):
    return np.max(np.abs(x1 - x2))

def distancia_coseno(x1, x2):
    norm_x1 = np.linalg.norm(x1)
    norm_x2 = np.linalg.norm(x2)
    if norm_x1 == 0 or norm_x2 == 0: return 1.0
    return 1 - (np.dot(x1, x2) / (norm_x1 * norm_x2))

# ==========================================
# 2. CLASIFICADORES
# ==========================================
class ClasificadorCentroides:
    """Clasificador basado en Centroides (Euclidiano por defecto)"""
    def __init__(self, metrica=distancia_euclidiana):
        self.metrica = metrica
        self.centroides = {}

    def fit(self, X, y):
        self.centroides = {}
        clases_unicas = np.unique(y)
        for clase in clases_unicas:
            # Calcular el promedio (centroide) de los puntos de esta clase
            puntos_clase = X[y == clase]
            self.centroides[clase] = np.mean(puntos_clase, axis=0)

    def predict(self, X):
        X = np.array(X)
        predicciones = []
        for x in X:
            # Calcular distancia a cada centroide
            distancias = {clase: self.metrica(x, centroide) for clase, centroide in self.centroides.items()}
            # Elegir la clase con la menor distancia
            clase_predicha = min(distancias, key=distancias.get)
            predicciones.append(clase_predicha)
        return np.array(predicciones)

class ClasificadorKNN:
    """Clasificador K-Nearest Neighbors"""
    def __init__(self, k=3, metrica=distancia_euclidiana):
        self.k = k
        self.metrica = metrica
        
    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        
    def predict(self, X):
        X = np.array(X)
        return np.array([self._predecir_uno(x) for x in X])
        
    def _predecir_uno(self, x):
        distancias = [self.metrica(x, x_train) for x_train in self.X_train]
        k_indices = np.argsort(distancias)[:self.k]
        k_etiquetas = [self.y_train[i] for i in k_indices]
        voto_mayoria = Counter(k_etiquetas).most_common(1)
        return voto_mayoria[0][0]

# ==========================================
# 3. MÉTODOS DE VALIDACIÓN DESDE CERO
# ==========================================
def calcular_accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

def validacion_hold_out(modelo, X, y, test_size=0.3):
    np.random.seed(42) # Para reproducibilidad
    indices = np.random.permutation(len(X))
    split = int(len(X) * (1 - test_size))
    
    idx_train, idx_test = indices[:split], indices[split:]
    X_train, X_test = X[idx_train], X[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]
    
    modelo.fit(X_train, y_train)
    predicciones = modelo.predict(X_test)
    return calcular_accuracy(y_test, predicciones)

def validacion_leave_one_out(modelo, X, y):
    aciertos = 0
    n = len(X)
    for i in range(n):
        # Separar el elemento i para test, el resto para train
        X_test, y_test = X[i:i+1], y[i:i+1]
        X_train = np.delete(X, i, axis=0)
        y_train = np.delete(y, i, axis=0)
        
        modelo.fit(X_train, y_train)
        prediccion = modelo.predict(X_test)
        if prediccion[0] == y_test[0]:
            aciertos += 1
            
    return aciertos / n

def validacion_k_fold(modelo, X, y, k=10):
    np.random.seed(42)
    indices = np.random.permutation(len(X))
    X_mezclado, y_mezclado = X[indices], y[indices]
    
    tamanio_fold = len(X) // k
    accuracies = []
    
    for i in range(k):
        inicio = i * tamanio_fold
        fin = inicio + tamanio_fold if i != k-1 else len(X)
        
        X_test = X_mezclado[inicio:fin]
        y_test = y_mezclado[inicio:fin]
        
        X_train = np.concatenate([X_mezclado[:inicio], X_mezclado[fin:]])
        y_train = np.concatenate([y_mezclado[:inicio], y_mezclado[fin:]])
        
        modelo.fit(X_train, y_train)
        predicciones = modelo.predict(X_test)
        accuracies.append(calcular_accuracy(y_test, predicciones))
        
    return np.mean(accuracies)

# ==========================================
# 4. EJECUCIÓN PRINCIPAL
# ==========================================
if __name__ == "__main__":
    # --- A. Cargar Dataset ---
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
    columnas = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'class']
    df = pd.read_csv(url, names=columnas)

    # --- B. EDA ---
    print("--- ANÁLISIS EXPLORATORIO DE DATOS (EDA) ---")
    print(f"Número de filas y columnas: {df.shape}")
    print("\nDistribución de clases:")
    print(df['class'].value_counts())
    print("\nEstadística fundamental (Media y Desviación Estándar):")
    print(df.describe().loc[['mean', 'std']])
    
    print("\nGenerando gráfica 2D...")
    sns.pairplot(df, hue='class', markers=["o", "s", "D"])
    plt.suptitle("Atributos agrupados por clase (Iris Dataset)", y=1.02)
    plt.show()

    # Preparar matrices numpy para los algoritmos
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    # --- C. Configurar Experimentos ---
    distancias = {
        'Euclidiana': distancia_euclidiana,
        'Manhattan': distancia_manhattan,
        'Chebyshev': distancia_chebyshev,
        'Coseno': distancia_coseno
    }
    valores_k = [1, 3, 5, 7, 9, 11] # Incluye 1NN y KNN general
    resultados = []

    print("\n--- EJECUTANDO CLASIFICADORES ---")
    
    # 1. Ejecutar Clasificador por Centroides (Euclidiano por definición, pero evaluamos con todas)
    for nombre_dist, func_dist in distancias.items():
        modelo = ClasificadorCentroides(metrica=func_dist)
        acc_holdout = validacion_hold_out(modelo, X, y)
        acc_loo = validacion_leave_one_out(modelo, X, y)
        acc_kfold = validacion_k_fold(modelo, X, y)
        
        resultados.append({
            'Clasificador': 'Centroides',
            'K / Config': 'N/A',
            'Distancia': nombre_dist,
            'Hold Out 70/30': f"{acc_holdout:.4f}",
            'Leave-One-Out': f"{acc_loo:.4f}",
            '10-Fold CV': f"{acc_kfold:.4f}"
        })

    # 2. Ejecutar KNN y 1NN
    for k in valores_k:
        nombre_modelo = '1NN' if k == 1 else 'KNN'
        for nombre_dist, func_dist in distancias.items():
            modelo = ClasificadorKNN(k=k, metrica=func_dist)
            
            acc_holdout = validacion_hold_out(modelo, X, y)
            acc_loo = validacion_leave_one_out(modelo, X, y)
            acc_kfold = validacion_k_fold(modelo, X, y)
            
            resultados.append({
                'Clasificador': nombre_modelo,
                'K / Config': f"K={k}",
                'Distancia': nombre_dist,
                'Hold Out 70/30': f"{acc_holdout:.4f}",
                'Leave-One-Out': f"{acc_loo:.4f}",
                '10-Fold CV': f"{acc_kfold:.4f}"
            })

    # --- D. Reporte Final ---
    print("\n--- TABLA COMPARATIVA DE RESULTADOS ---")
    df_resultados = pd.DataFrame(resultados)
    print(df_resultados.to_string(index=False))