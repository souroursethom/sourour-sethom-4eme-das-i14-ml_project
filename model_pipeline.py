"""
Pipeline ML - Churn (Atelier 2 : Modularisation du code)
Point d'accès unique aux fonctions modularisées.
"""

from src.preprocessing.prepare_data import prepare_data
from src.model import (
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)

__all__ = [
    "prepare_data",
    "train_model",
    "evaluate_model",
    "save_model",
    "load_model",
    "predict",
]
