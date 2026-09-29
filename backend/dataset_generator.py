"""
Dataset Adapter: Connects CMU Keystroke Benchmark Dataset with the Live Application
"""

from typing import Tuple
import pandas as pd
from backend.cmu_dataset_loader import load_cmu_benchmark_dataset


def generate_benchmark_keystroke_dataset(
    num_users: int = 15,
    samples_per_user: int = 40,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Returns real keystroke feature vectors extracted from the official CMU
    Keystroke Benchmark dataset (Killourhy & Maxion, 2009 / Kaggle).
    """
    return load_cmu_benchmark_dataset(
        num_users=num_users,
        samples_per_user=samples_per_user,
        random_state=random_state
    )
