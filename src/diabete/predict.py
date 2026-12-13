"""Fonctions de prédiction réutilisées par l'application et les tests."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .data import FEATURES

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "model.joblib"


@lru_cache(maxsize=1)
def load_model(path: str | Path = MODEL_PATH) -> dict:
    return joblib.load(path)


def predict_risk(patient: dict, bundle: dict | None = None) -> float:
    """Retourne la probabilité (0-1) d'être diabétique pour un patient décrit par un dict."""
    bundle = bundle or load_model()
    missing = [f for f in FEATURES if f not in patient]
    if missing:
        raise ValueError(f"Variables manquantes : {missing}")
    X = pd.DataFrame([{f: patient[f] for f in FEATURES}])
    return float(bundle["pipeline"].predict_proba(X)[0, 1])


def risk_level(proba: float) -> str:
    if proba < 0.3:
        return "Faible"
    if proba < 0.6:
        return "Modéré"
    return "Élevé"
