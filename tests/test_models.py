from sklearn.metrics import accuracy_score
from src.data_loader import load_dataset
from src.models import train_logistic_regression, train_random_forest
from src.preprocessor import preprocess_data


def test_data_dimensions():
    """Перевіряє коректність розмірності даних."""
    df = load_dataset("data/dataset.csv")
    X_train, X_test, y_train, _, _, _ = preprocess_data(df)
    assert X_train.shape[0] > 0
    assert X_train.shape[1] == X_test.shape[1]
    assert len(y_train) == X_train.shape[0]


def test_models_train():
    """Перевіряє навчання моделей та формування прогнозів."""
    df = load_dataset("data/dataset.csv")
    X_train, X_test, y_train, y_test, _, _ = preprocess_data(df)
    rf = train_random_forest(X_train, y_train)
    lr = train_logistic_regression(X_train, y_train)
    assert len(rf.predict(X_test)) == len(y_test)
    assert len(lr.predict(X_test)) == len(y_test)


def test_model_accuracy():
    """Перевіряє, що точність моделі перевищує 0.5."""
    df = load_dataset("data/dataset.csv")
    X_train, X_test, y_train, y_test, _, _ = preprocess_data(df)
    rf = train_random_forest(X_train, y_train)
    assert accuracy_score(y_test, rf.predict(X_test)) > 0.5