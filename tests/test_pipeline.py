import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from diabete.data import FEATURES, TARGET, clean, generate_synthetic  # noqa: E402
from diabete.predict import predict_risk, risk_level  # noqa: E402
from diabete.train import build_pipeline  # noqa: E402


def test_synthetic_has_pima_format():
    df = generate_synthetic(200)
    assert list(df.columns) == FEATURES + [TARGET]
    assert set(df[TARGET].unique()) <= {0, 1}
    assert 0.15 < df[TARGET].mean() < 0.6


def test_clean_converts_zeros_to_nan():
    df = generate_synthetic(500)
    cleaned = clean(df)
    assert cleaned["Insulin"].isna().sum() == (df["Insulin"] == 0).sum()
    assert cleaned["Pregnancies"].isna().sum() == 0  # 0 grossesse est une vraie valeur


def test_pipeline_fits_and_predicts_probabilities():
    df = generate_synthetic(300)
    pipe = build_pipeline(LogisticRegression(max_iter=500)).fit(df[FEATURES], df[TARGET])
    proba = pipe.predict_proba(df[FEATURES])[:, 1]
    assert np.all((proba >= 0) & (proba <= 1))


def test_saved_model_risk_increases_with_glucose():
    base = {"Pregnancies": 1, "Glucose": 90, "BloodPressure": 70, "SkinThickness": 0,
            "Insulin": 0, "BMI": 25.0, "DiabetesPedigreeFunction": 0.3, "Age": 30}
    high = {**base, "Glucose": 190, "BMI": 40.0, "Age": 60}
    assert predict_risk(high) > predict_risk(base)


def test_risk_level_thresholds():
    assert risk_level(0.1) == "Faible"
    assert risk_level(0.45) == "Modéré"
    assert risk_level(0.9) == "Élevé"
