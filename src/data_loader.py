import os
import pandas as pd
from sklearn.datasets import load_wine


def load_dataset(filepath: str = "data/dataset.csv") -> pd.DataFrame:
    """Завантажує датасет Wine та зберігає його у CSV за потреби."""
    if not os.path.exists(filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        df = load_wine(as_frame=True).frame
        df.to_csv(filepath, index=False)
    return pd.read_csv(filepath)