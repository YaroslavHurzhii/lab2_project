import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, silhouette_score


def train_random_forest(
    X, y, n_estimators: int = 100, random_state: int = 123
) -> RandomForestClassifier:
    """Навчає та повертає модель Random Forest."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X, y)
    return model


def train_logistic_regression(
    X, y, C: float = 1.0, random_state: int = 123
) -> LogisticRegression:
    """Навчає та повертає модель Logistic Regression."""
    model = LogisticRegression(C=C, max_iter=1000, random_state=random_state)
    model.fit(X, y)
    return model


def tune_hyperparameters(X_train, y_train, X_test, y_test) -> dict:
    """Досліджує вплив гіперпараметрів на точність моделей."""
    rf_results = {
        n: round(accuracy_score(y_test, train_random_forest(X_train, y_train, n).predict(X_test)), 4)
        for n in [10, 50, 100]
    }
    lr_results = {
        c: round(accuracy_score(y_test, train_logistic_regression(X_train, y_train, c).predict(X_test)), 4)
        for c in [0.01, 0.1, 1.0]
    }
    return {"random_forest": rf_results, "logistic_regression": lr_results}


def run_kmeans_clustering(X, k_range=range(2, 11), random_state: int = 123) -> dict:
    """Виконує кластеризацію K-means та PCA-проєкцію до 2 компонент."""
    k_values = list(k_range)
    inertias, silhouettes, labels_map = [], [], {}

    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X, labels))
        labels_map[k] = labels

    best_k = k_values[int(np.argmax(silhouettes))]
    X_pca = PCA(n_components=2, random_state=random_state).fit_transform(X)

    return {
        "k_values": k_values,
        "inertias": inertias,
        "silhouettes": silhouettes,
        "best_k": best_k,
        "best_silhouette": round(max(silhouettes), 4),
        "best_labels": labels_map[best_k],
        "X_pca": X_pca,
    }