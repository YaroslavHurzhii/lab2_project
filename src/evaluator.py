import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    """Обчислює метрики багатокласової класифікації та матрицю плутанини."""
    y_pred = model.predict(X_test)
    return {
        "Модель": model_name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "F1-score": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "cm": confusion_matrix(y_test, y_pred),
    }


def plot_classification_results(results: list, save_dir: str = ".") -> None:
    """Будує графік порівняння моделей та матрицю плутанини."""
    df_res = pd.DataFrame([{k: v for k, v in r.items() if k != "cm"} for r in results])
    ax = df_res.set_index("Модель")[["Accuracy", "Precision", "Recall", "F1-score"]].plot(
        kind="bar", figsize=(8, 5), rot=0
    )
    ax.set_title("Порівняння моделей класифікації (Wine)")
    ax.set_ylabel("Значення метрики")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/classification_comparison.png", dpi=150)
    plt.close()

    best = max(results, key=lambda r: r["F1-score"])
    cm = best["cm"]
    n_classes = cm.shape[0]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_title(f"Матриця плутанини ({best['Модель']})")
    ax.set_xlabel("Прогноз")
    ax.set_ylabel("Фактичний клас")
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    for i in range(n_classes):
        for j in range(n_classes):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/confusion_matrix.png", dpi=150)
    plt.close()


def plot_clustering_results(cluster_res: dict, save_dir: str = ".") -> None:
    """Будує графіки методу ліктя, Silhouette Score та PCA-кластерів."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(cluster_res["k_values"], cluster_res["inertias"], marker="o")
    ax1.set_title("Метод ліктя (Inertia)")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Inertia")
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.plot(cluster_res["k_values"], cluster_res["silhouettes"], marker="s", color="green")
    ax2.set_title("Silhouette Score")
    ax2.set_xlabel("k")
    ax2.set_ylabel("Score")
    ax2.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/clustering_elbow.png", dpi=150)
    plt.close()

    X_pca = cluster_res["X_pca"]
    plt.figure(figsize=(7, 5))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_res["best_labels"], cmap="viridis", alpha=0.8)
    plt.title(f"Кластери через PCA (k={cluster_res['best_k']})")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.colorbar(scatter, label="Кластер")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/clustering_pca.png", dpi=150)
    plt.close()