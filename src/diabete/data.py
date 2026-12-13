"""Chargement des données (dataset réel Pima) ou génération de données synthétiques
au même format, pour pouvoir tester tout le pipeline sans téléchargement."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET = "Outcome"

# Dans le dataset Pima, la valeur 0 signifie "mesure manquante" pour ces colonnes
ZERO_MEANS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

REAL_DATA_PATH = Path("data/diabetes.csv")


def generate_synthetic(n: int = 768, seed: int = 42) -> pd.DataFrame:
    """Génère un jeu de données réaliste au format Pima (mêmes colonnes, mêmes ordres de grandeur).

    Le risque de diabète est simulé via un modèle logistique où le glucose, l'IMC,
    l'âge et les antécédents familiaux jouent le rôle principal, comme dans la littérature.
    """
    rng = np.random.default_rng(seed)
    age = np.clip(rng.gamma(2.2, 7, n) + 21, 21, 81).round()
    pregnancies = np.clip(rng.poisson(np.clip((age - 18) / 6, 0.3, 8)), 0, 17)
    bmi = np.clip(rng.normal(32, 7, n), 18, 67).round(1)
    dpf = np.clip(rng.lognormal(-1.0, 0.6, n), 0.08, 2.4).round(3)
    latent = rng.normal(0, 1, n)  # facteur métabolique caché
    glucose = np.clip(100 + 18 * latent + 0.6 * (bmi - 32) + 0.3 * (age - 33) + rng.normal(0, 15, n), 44, 199).round()
    bp = np.clip(rng.normal(70 + 0.25 * (age - 33) + 0.3 * (bmi - 32), 11, n), 30, 122).round()
    skin = np.clip(rng.normal(20 + 0.7 * (bmi - 32), 8, n), 7, 99).round()
    insulin = np.clip(rng.lognormal(4.6 + 0.008 * (glucose - 120), 0.55), 14, 846).round()

    logit = (
        -9.3
        + 0.037 * glucose
        + 0.085 * bmi
        + 0.95 * dpf
        + 0.028 * age
        + 0.11 * pregnancies
        + rng.normal(0, 0.5, n)
    )
    outcome = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    df = pd.DataFrame(
        {
            "Pregnancies": pregnancies.astype(int),
            "Glucose": glucose.astype(int),
            "BloodPressure": bp.astype(int),
            "SkinThickness": skin.astype(int),
            "Insulin": insulin.astype(int),
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age.astype(int),
            TARGET: outcome,
        }
    )
    # Reproduire les valeurs manquantes codées 0 du vrai dataset
    for col, rate in {"Glucose": 0.007, "BloodPressure": 0.045, "SkinThickness": 0.30, "Insulin": 0.49, "BMI": 0.015}.items():
        df.loc[rng.random(n) < rate, col] = 0
    return df


def load_data(path: str | Path | None = None, allow_synthetic: bool = True) -> tuple[pd.DataFrame, str]:
    """Charge le CSV réel s'il existe, sinon des données synthétiques.

    Retourne (dataframe, source) où source vaut 'real' ou 'synthetic'.
    """
    path = Path(path) if path else REAL_DATA_PATH
    if path.exists():
        df = pd.read_csv(path)
        missing = set(FEATURES + [TARGET]) - set(df.columns)
        if missing:
            raise ValueError(f"Colonnes manquantes dans {path}: {sorted(missing)}")
        return df[FEATURES + [TARGET]], "real"
    if not allow_synthetic:
        raise FileNotFoundError(f"{path} introuvable. Voir data/README.md pour le télécharger.")
    return generate_synthetic(), "synthetic"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remplace les 0 impossibles par NaN (ils seront imputés dans le pipeline)."""
    df = df.copy()
    for col in ZERO_MEANS_MISSING:
        if col in df.columns:
            df[col] = df[col].replace(0, np.nan)
    return df


def zeros_to_nan(X) -> pd.DataFrame:
    """Version utilisée dans le pipeline sklearn (doit être importable pour le pickle)."""
    return clean(pd.DataFrame(X, columns=FEATURES))
