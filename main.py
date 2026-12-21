import os
import joblib
import pandas as pd

from src.data_loader import load_dataset
from src.evaluator import evaluate_model, plot_classification_results, plot_clustering_results
from src.models import (
    run_kmeans_clustering,
    train_logistic_regression,
    train_random_forest,
    tune_hyperparameters,
)
from src.preprocessor import preprocess_data


def main() -> None:
    """Запускає повний пайплайн навчання, оцінювання, кластеризації та збереження моделі."""
    df = load_dataset("data/dataset.csv")
    print(f"Записів: {len(df)}, ознак: {df.shape[1] - 1}, класів: {df['target'].nunique()}")

    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_data(df)

    tuning = tune_hyperparameters(X_train, y_train, X_test, y_test)
    print("\nГіперпараметри (Accuracy):")
    print("  Random Forest (n_estimators):", tuning["random_forest"])
    print("  Logistic Regression (C):", tuning["logistic_regression"])

    best_n = max(tuning["random_forest"], key=tuning["random_forest"].get)
    best_c = max(tuning["logistic_regression"], key=tuning["logistic_regression"].get)

    rf_model = train_random_forest(X_train, y_train, n_estimators=best_n)
    lr_model = train_logistic_regression(X_train, y_train, C=best_c)

    results = [
        evaluate_model(rf_model, X_test, y_test, f"Random Forest (n={best_n})"),
        evaluate_model(lr_model, X_test, y_test, f"Logistic Regression (C={best_c})"),
    ]
    print("\nПорівняння моделей:")
    print(pd.DataFrame([{k: v for k, v in r.items() if k != "cm"} for r in results]))

    plot_classification_results(results)

    cluster_res = run_kmeans_clustering(X_train)
    print(f"\nK-means: best_k={cluster_res['best_k']}, Silhouette={cluster_res['best_silhouette']}")
    plot_clustering_results(cluster_res)

    best_model = rf_model if results[0]["F1-score"] >= results[1]["F1-score"] else lr_model
    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {"model": best_model, "scaler": scaler, "feature_names": feature_names},
        "models/model.pkl",
    )
    print("\nМодель збережено у models/model.pkl")


if __name__ == "__main__":
    main()