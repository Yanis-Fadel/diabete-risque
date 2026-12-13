"""Entraînement et évaluation des modèles de prédiction du risque de diabète.

Usage :
    python -m diabete.train            # utilise data/diabetes.csv s'il existe, sinon données synthétiques
    python -m diabete.train --data chemin/vers/fichier.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .data import FEATURES, TARGET, load_data, zeros_to_nan

SEED = 42
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


def build_pipeline(estimator) -> Pipeline:
    """Pipeline complet : 0 -> NaN, imputation par la médiane, standardisation, modèle.

    Le nettoyage est DANS le pipeline : l'appli peut donc envoyer les données brutes.
    """
    preprocess = ColumnTransformer(
        [("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), FEATURES)]
    )
    return Pipeline(
        [
            ("zeros", FunctionTransformer(zeros_to_nan, feature_names_out="one-to-one")),
            ("prep", preprocess),
            ("model", estimator),
        ]
    )


def candidate_models() -> dict:
    return {
        "Régression logistique": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, class_weight="balanced", random_state=SEED
        ),
    }


def main(data_path: str | None = None) -> dict:
    df, source = load_data(data_path)
    print(f"Données : {source} ({len(df)} lignes, {df[TARGET].mean():.1%} de diabétiques)")

    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    # 1) Comparaison des modèles par validation croisée (sur le train uniquement)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = {}
    for name, est in candidate_models().items():
        scores = cross_val_score(build_pipeline(est), X_train, y_train, cv=cv, scoring="roc_auc")
        cv_scores[name] = {"auc_mean": float(scores.mean()), "auc_std": float(scores.std())}
        print(f"  {name:25s} AUC CV = {scores.mean():.3f} ± {scores.std():.3f}")

    best_name = max(cv_scores, key=lambda k: cv_scores[k]["auc_mean"])
    print(f"Meilleur modèle : {best_name}")

    # 2) Entraînement final et évaluation sur le jeu de test (jamais vu)
    pipe = build_pipeline(candidate_models()[best_name]).fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    test_metrics = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
    }
    print("Test :", {k: round(v, 3) for k, v in test_metrics.items()})

    # 3) Importance des variables (permutation = indépendante du modèle)
    imp = permutation_importance(pipe, X_test, y_test, scoring="roc_auc", n_repeats=20, random_state=SEED)
    importances = pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False)

    # 4) Sauvegardes
    MODELS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "figures").mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "features": FEATURES, "model_name": best_name, "data_source": source},
                MODELS_DIR / "model.joblib")

    metrics = {
        "data_source": source,
        "n_rows": int(len(df)),
        "positive_rate": float(df[TARGET].mean()),
        "cv": cv_scores,
        "best_model": best_name,
        "test": test_metrics,
        "importances": {k: float(v) for k, v in importances.items()},
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    _save_figures(pipe, X_test, y_test, importances)
    print(f"Modèle sauvegardé dans {MODELS_DIR/'model.joblib'}, rapports dans {REPORTS_DIR}/")
    return metrics


def _save_figures(pipe, X_test, y_test, importances):
    fig_dir = REPORTS_DIR / "figures"
    color = "#2a6f97"

    fig, ax = plt.subplots(figsize=(5, 4))
    fpr, tpr, _ = roc_curve(y_test, pipe.predict_proba(X_test)[:, 1])
    auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
    ax.plot(fpr, tpr, color=color, lw=2, label=f"Modèle (AUC = {auc:.2f})")
    ax.set_xlabel("Taux de faux positifs"); ax.set_ylabel("Taux de vrais positifs"); ax.legend(loc="lower right")
    ax.plot([0, 1], [0, 1], "--", color="#999")
    ax.set_title("Courbe ROC (jeu de test)")
    fig.tight_layout(); fig.savefig(fig_dir / "roc.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(pipe, X_test, y_test, ax=ax, cmap="Blues",
                                          display_labels=["Non diabétique", "Diabétique"], colorbar=False)
    ax.set_title("Matrice de confusion (seuil 0,5)")
    fig.tight_layout(); fig.savefig(fig_dir / "confusion.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    importances.sort_values().plot.barh(ax=ax, color=color)
    ax.set_xlabel("Perte d'AUC quand la variable est mélangée")
    ax.set_title("Importance des variables (permutation)")
    fig.tight_layout(); fig.savefig(fig_dir / "importance.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=None, help="Chemin du CSV (par défaut data/diabetes.csv)")
    main(parser.parse_args().data)
